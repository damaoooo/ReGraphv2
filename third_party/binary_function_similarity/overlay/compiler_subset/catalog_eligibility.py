"""Author Catalog1 minimum-size guard; never turn its CSV error sentinel into a hash."""
import re

def supported(size,signature):
 size=int(size)
 if size<4:
  if signature not in ['min_function_size_error',"['min_function_size_error']"]:raise ValueError('Unexpected short-function Catalog output')
  return False
 if not re.fullmatch(r'[0-9]+(?:;[0-9]+){127}',signature):raise ValueError('Malformed Catalog128 signature')
 return True
