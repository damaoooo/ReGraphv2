"""Cache deterministic author feature decoding; preserve matching network and packing."""
from functools import lru_cache
import numpy as np

def install_cache(gen,capacity=20000):
 import networkx as nx
 from core.graph_factory_utils import str_to_scipy_sparse
 @lru_cache(maxsize=capacity)
 def decode(binary,address):
  f=gen._fdict[binary][address]
  return nx.DiGraph(str_to_scipy_sparse(f['graph'])),str_to_scipy_sparse(f[gen._features_type])
 def pairs():
  rows=gen._func[['idb_path_1','fva_1','idb_path_2','fva_2']].to_numpy()
  while True:
   for b1,a1,b2,a2 in rows:
    g1,f1=decode(b1,a1);g2,f2=decode(b2,a2)
    yield ((g1,g2),(f1,f2))
 gen._get_next_pair_it=pairs();return decode
