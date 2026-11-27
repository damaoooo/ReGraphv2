if __name__ != "__main__":
    import pytest
    pytest.skip("Executed inside the dedicated CPU model container", allow_module_level=True)

"""Compare compiled author-patched FSS with all four shipped signature fixtures."""
import csv
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, '/repo/Models/functionsimsearch')
from fss_simhasher import compute_simhashes

reference=Path('/repo/Models/functionsimsearch/testdata')
rows_checked=0
for imm,mnem,graph in [(4,.05,1),(0,0,1),(0,1,1),(1,1,1)]:
    with tempfile.TemporaryDirectory() as temp:
        compute_simhashes(str(reference/'fss_jsons'), temp,imm,mnem,graph)
        got=[]
        for f in Path(temp).glob('*.csv'):
            got.extend(csv.DictReader(f.open()))
        expected=list(csv.DictReader((reference/'fss_csvs'/('IMM:%.2f_MNEM:%.2f_GRAPH:%.2f.csv'%(imm,mnem,graph))).open()))
        def stable(rows):
            return sorted(({k:v for k,v in r.items() if k!='time'} for r in rows), key=lambda r:(r['path'],r['address']))
        assert stable(got)==stable(expected), (imm,mnem,graph,got,expected)
        rows_checked+=len(got)
print('MODEL_GATE_RESULT '+json.dumps({'model':'fss','golden_configurations':4,'rows_checked':rows_checked,'signature_exact':True}))
