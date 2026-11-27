if __name__ != "__main__":
    import pytest
    pytest.skip("Executed inside the dedicated CPU model container", allow_module_level=True)

"""C/Python author algorithm equality on byte and signature-length boundaries."""
import json
import random
import sys
sys.path.insert(0, '/code')
from catalog1.catalog_fast import sign
from catalog1.catalog_slow import slow_sign
rng=random.Random(11)
cases=[b'abcd',b'\0'*4,b'\xff'*5,bytes(range(256))]
cases.extend(bytes(rng.randrange(256) for _ in range(n)) for n in [4,7,16,31,128,1024])
checks=0
for data in cases:
    for n in [16,32,64,128]:
        assert sign(data,n)==slow_sign(data,n)
        checks+=1
for data in [b'',b'1',b'123']:
    for method in [sign,slow_sign]:
        try:
            method(data,128)
        except Exception:
            pass
        else:
            raise AssertionError('short input accepted')
print('MODEL_GATE_RESULT '+json.dumps({'model':'catalog1','c_python_exact_cases':checks,'short_inputs_rejected':True}))
