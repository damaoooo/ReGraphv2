import pytest
from compiler_subset.catalog_eligibility import supported

def test_author_list_sentinel_and_size_guard():
 assert not supported(1,"['min_function_size_error']")
 assert not supported(3,'min_function_size_error')
 assert supported(4,';'.join(['17']*128))
 with pytest.raises(ValueError):supported(5,"['min_function_size_error']")
 with pytest.raises(ValueError):supported(5,'1;2')
