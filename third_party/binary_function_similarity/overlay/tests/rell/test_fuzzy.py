import base64
import pytest
from rell.fuzzy import catalog_bytes


def test_catalog_preserves_sorted_basicblock_bytes():
    f={'nodes':[20,3], 'basic_blocks':{'20':{'bb_len':3,'b64_bytes':base64.b64encode(b'xyz').decode()},'3':{'bb_len':4,'b64_bytes':base64.b64encode(b'abcd').decode()}}}
    assert catalog_bytes(f)==b'abcdxyz'
    f['basic_blocks']['20']['bb_len']=4
    with pytest.raises(ValueError):catalog_bytes(f)


def test_catalog_rejects_missing_blocks():
    with pytest.raises(ValueError):catalog_bytes({'nodes':[1],'basic_blocks':{}})
