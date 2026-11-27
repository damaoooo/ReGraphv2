"""Unit tests for irnorm.normalize. Run: python test_irnorm.py"""
import random
import re

from irnorm import normalize

F = '''@func0 = external global i8
@func1 = external hidden constant [70000 x i8]

declare ptr @func2()

define i32 @func3(i32 %.1) {
"@0":
%.6 = load i8, ptr @func0, align 1
%.7 = icmp ne i8 %.6, 0
br i1 %.7, label %"@5", label %"@2"

"@2":
%.9 = getelementptr [70000 x i8], ptr @func1, i32 0, i32 70000 ; comment
%.13 = call i32 @llvm.fshl.i32(i32 %.1, i32 %.1, i32 3) #2
%.14 = call i32 @func4(ptr %.9), !tbaa !5
br label %"@5"

"@5":
%var1 = phi i32 [ %.1, %"@0" ], [ %.14, %"@2" ]
%.19 = add i32 %var1, <HUGE_INT>
ret i32 %.19
}

declare extern_weak i32 @func4(ptr)
attributes #2 = { nounwind }'''


def rename(text, seed):
    """A random bijective renaming of every local name, label number and @funcN, plus shuffled declare lines."""
    rnd = random.Random(seed)
    locs = sorted(set(re.findall(r'%(\.\d+|var\d+)', text)))
    labs = sorted(set(re.findall(r'"@(\d+)"', text)))
    funcs = sorted(set(re.findall(r'@func(\d+)', text)))
    lmap = dict(zip(locs, [f".{n}" for n in rnd.sample(range(1000, 2000), len(locs))]))
    bmap = dict(zip(labs, [str(n) for n in rnd.sample(range(500, 900), len(labs))]))
    fmap = dict(zip(funcs, [str(n) for n in rnd.sample(range(100, 200), len(funcs))]))
    t = re.sub(r'%(\.\d+|var\d+)', lambda m: "%" + lmap[m.group(1)], text)
    t = re.sub(r'"@(\d+)"', lambda m: f'"@{bmap[m.group(1)]}"', t)
    t = re.sub(r'@func(\d+)', lambda m: "@func" + fmap[m.group(1)], t)
    head = [l for l in t.split("\n") if l.startswith(("declare", "@"))]
    rnd.shuffle(head)
    rest = [l for l in t.split("\n") if not l.startswith(("declare", "@"))]
    return "\n".join(head + rest)


def test_invariant_to_names():
    base = normalize(F)
    for s in range(50):
        assert normalize(rename(F, s)) == base, s


def test_rules():
    n = normalize(F)
    lines = n.split("\n")
    assert lines[0] == "define i32 @g0(i32 %v0) {", lines[0]
    assert lines[1] == "b0:"
    assert "br i1 %v2, label %b1, label %b2" in n            # labels numbered by first appearance
    assert "%v6 = phi i32 [ %v0, %b0 ], [ %v5, %b2 ]" in n     # def and uses consistent
    assert "align" not in n and "!" not in n and "#" not in n and ";" not in n
    assert "declare" not in n and "external" not in n and "attributes" not in n
    assert "[70000 x i8]" in n                                 # array size is a type: kept
    assert "i32 0, i32 IMM" in n                               # big literal -> IMM
    assert "@llvm.fshl.i32" in n                               # intrinsic name kept
    assert "@g1" in n and "@g2" in n and "@g3" in n             # @func0/1/4 renumbered in body order
    assert "<HUGE_INT>" in n and "i32 3)" in n                  # binned / small constants kept
    assert n.endswith("}")


def test_small_constants_and_types():
    t = 'define void @func9() {\n"@1":\n%.2 = add i64 65535, 65536\n%.3 = mul i8 -70000, 16\nret void\n}'
    n = normalize(t)
    assert "add i64 65535, IMM" in n and "mul i8 IMM, 16" in n, n


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print(normalize(F))
