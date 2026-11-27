"""Name-free normalization of one lifted function's IR text, for IR edit distances (R2, 2026-11-04).

Input: the irsim / rell text of one function, i.e. the ReLL text after _opt_initial_purify + Tokenizer
normalize_file (globals and callees already anonymized to @funcN, integer constants already binned to
0..16 / <MED_INT> / <LARGE_INT> / <HUGE_INT>, hex to <HEX_CONST>). On top of that:

  1. local names: SSA values and arguments (%.12, %var3, %x, ...) -> %v0, %v1, ... and basic-block labels
     ("@4": / %"@4") -> b0: / %b0, ... separately, both in order of first appearance; a label's definition
     and its uses get the same name;
  2. anonymized globals / callees @funcN -> @g0, @g1, ... in order of first appearance inside the kept text
     (the function's own name in its define line is therefore @g0); named symbols that carry meaning across
     builds (@llvm.* intrinsics, lifter helpers such as @.divsi3_skip_div0_test) are kept;
  3. integer literals with |value| >= 65536 -> IMM (array sizes in types such as [65536 x i8] are types and
     are kept); in practice the binning above already removed almost all of them;
  4. removed: ", align N", metadata ("!name !N", "!N"), attribute groups (#N), comments (; ...), and every
     line outside the function body (declare lines, "@funcN = external ..." globals, attributes lines);
  5. types are kept.
Variant keep_decls=True: rule 4 without dropping the declare / "@... = external" lines (renamed like the body).
On a coreutils sample these lines carry callee / global signatures and dropping them lowers the Oc AUC by ~0.015,
so both forms are computed.

Distances are computed on whitespace tokens of the result, as in compute_dist.py.
"""
import re

LABEL_DEF = re.compile(r'^(\s*)("[^"]*"|[-a-zA-Z$._0-9]+):')
LOCAL = re.compile(r'%"[^"]*"|%[-a-zA-Z$._0-9]+')
ANON = re.compile(r'@func\d+\b')
ALIGN = re.compile(r',\s*align\s+\d+')
META = re.compile(r',?\s*!(?:[-a-zA-Z$._0-9]+|\d+)(?:\s+!\d+)?')
ATTR = re.compile(r'\s#\d+\b')
COMMENT = re.compile(r'\s*;.*$')
# a decimal literal not glued to a name / type / label: not after i (i64), %, @, ", . (%.12), word chars; not an
# array size (followed by " x ")
INT = re.compile(r'(?<![\w%@".$-])(-?\d+)(?![\w.$"])(?!\s+x\s)')


def body_lines(text, keep_decls=False):
    """The define line, the body and the closing brace; everything outside the function is dropped.
    keep_decls=True (variant): also keep the declare / global lines (attributes lines are always dropped)."""
    lines = text.split("\n")
    if keep_decls:
        return [l for l in lines if l.strip() and not l.startswith("attributes ")]
    start = next((k for k, l in enumerate(lines) if l.startswith("define ")), None)
    if start is None:
        return [l for l in lines if l.strip() and not l.startswith(("declare ", "@", "attributes "))]
    end = next((k for k in range(start, len(lines)) if lines[k].startswith("}")), len(lines) - 1)
    return lines[start:end + 1]


def _imm(m):
    v = int(m.group(1))
    return "IMM" if abs(v) >= 65536 else m.group(1)


def normalize(text, keep_decls=False):
    if text is None:
        return None
    out = []
    for line in body_lines(text, keep_decls):
        line = COMMENT.sub("", line)
        line = ALIGN.sub("", line)
        line = META.sub("", line)
        line = ATTR.sub("", line)
        out.append(line)
    labels = {m.group(2) for l in out if (m := LABEL_DEF.match(l)) and not l.startswith("define ")}
    names, globs, count = {}, {}, {"b": 0, "v": 0}

    def local(key):  # key: the name without the leading %, quotes kept ("@4")
        if key not in names:
            kind = "b" if key in labels else "v"
            names[key] = kind + str(count[kind])
            count[kind] += 1
        return names[key]

    def glob(m):
        g = m.group(0)
        if g not in globs:
            globs[g] = f"@g{len(globs)}"
        return globs[g]

    res = []
    for line in out:
        m = LABEL_DEF.match(line)
        if m and not line.startswith("define "):
            head = m.group(1) + local(m.group(2))
            rest = line[m.end(2):]
        else:
            head, rest = "", line
        rest = LOCAL.sub(lambda x: "%" + local(x.group(0)[1:]), rest)
        rest = ANON.sub(glob, rest)
        rest = INT.sub(_imm, rest)
        res.append(head + rest)
    return "\n".join(l for l in res if l.strip())


def tokens(text, keep_decls=False):
    return normalize(text, keep_decls).split()
