"""EIR pilot: turn one rev.ng `isolate` archive into ReLL-style normalized text per function and measure it.

For every isolated function (bitcode, LLVM 16): llvm-dis (rev.ng's LLVM 16) -> keep only the module as-is ->
_opt_initial_purify (strip metadata, system opt 18) -> Tokenizer.normalize_file -> ReLL BPE token count.
Functions are named local_<addr>_<arch> by rev.ng; they are matched to the test pool by (bin, fva == addr).
usage: eir_text.py <isolate.tar> <bin as in keys.parquet, e.g. nmap/x64-gcc-7-O2_ncat> <dataset1|coreutils> <out.parquet>
"""
import os, re, subprocess, sys, tarfile, tempfile
from pathlib import Path

R2T = Path('/artifact/rell')  # main checkout = modernBERT-gnn 422068a (same code as r2-train) and has the built LLVM plugins
sys.path[:0] = [str(R2T), str(R2T / 'Scripts')]
os.environ.setdefault('USE_TORCH', '0')
import pandas as pd
from tokenizers import Tokenizer
from GraphBuilder.graph_generator import _opt_initial_purify
from Tokenizer.normalizer import normalize_file

DIS = '/home/user/tools/revng/root/lib64/llvm/llvm/bin/llvm-dis'
TOK = Tokenizer.from_file(str(R2T / 'Tokenizer/output_tokenizer/llvm_ir_bpe.json'))
LOCAL = re.compile(r'define [^@]*@local_(0x[0-9a-f]+)_')

tar_path, bin_key, ds, out = sys.argv[1:5]
rows = []
with tempfile.TemporaryDirectory() as td, tarfile.open(tar_path) as t:
    members = [m for m in t.getmembers() if m.isfile() and '/function/' in '/' + m.name]
    for m in members:
        addr = m.name.rsplit('/', 1)[-1].split(':')[0]
        bc = Path(td) / 'f.bc'; ll = Path(td) / f'{addr}.ll'
        bc.write_bytes(t.extractfile(m).read())
        rec = {'addr': int(addr, 16), 'raw_lines': None, 'ok': False, 'ntok': None, 'nchars': None}
        if subprocess.run([DIS, str(bc), '-o', str(ll)], capture_output=True).returncode == 0:
            raw = ll.read_text()
            rec['raw_lines'] = raw.count('\n')
            work = Path(td) / 'w'; work.mkdir(exist_ok=True)
            pur = _opt_initial_purify(str(ll), str(work))
            if pur:
                text = normalize_file(pur)
                os.remove(pur)
                body = text[text.find('define'):] if 'define' in text else text
                rec.update(ok=True, nchars=len(body), ntok=len(TOK.encode(text).ids))
        rows.append(rec)
df = pd.DataFrame(rows)
keys = pd.read_parquet(f'/artifact/rell/workspace/exp/pools/{ds}/keys.parquet')
k = keys[keys.bin == bin_key].copy()
k['fva_int'] = k.fva.map(lambda x: int(x, 16) if isinstance(x, str) else int(x))
# rev.ng loads position-independent ELFs (ET_DYN) at its own base (0x400000 on x86-64), IDA keeps the ELF vaddr:
# pick the load offset that matches the most pool functions (0 for ET_EXEC).
have = set(df.addr)
offset = max((0, 0x400000, 0x10000, 0x8000, 0x100000, 0x1000000, 0x10000000, 0x120000000),
             key=lambda o: sum((f + o) in have for f in k.fva_int))
k['addr'] = k.fva_int + offset
m = k.merge(df, on='addr', how='left')
print(f'load offset 0x{offset:x}')
m.to_parquet(out)
print(f'{bin_key}: rev.ng functions {len(df)} (text ok {df.ok.sum()}), pool functions {len(k)}, '
      f'pool matched {m.ok.notna().sum()} ({m.ok.notna().mean()*100:.1f}%), matched+text {int(m.ok.fillna(False).sum())}')
