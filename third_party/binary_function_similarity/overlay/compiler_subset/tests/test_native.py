import numpy as np
from compiler_subset.native import Catalog,fss_ranks

def test_catalog_is_set_jaccard_with_repeated_negative_occurrences():
 sets=[[1,1,3],[3,1],[1,2],[8],[1,3,4]];c=Catalog(sets);a=np.array([0,2]);p=np.array([4,3]);n=np.array([[1,1,2,3],[0,1,1,4]])
 expected=[]
 for aa,pp,nn in zip(a,p,n):
  aa=set(sets[aa]);pp=set(sets[pp]);sp=len(aa&pp)/len(aa|pp)
  expected.append(1+sum(len(aa&set(sets[x]))/len(aa|set(sets[x]))>sp for x in nn))
 for threads in [1,3]:assert c.ranks(a,p,n,threads).tolist()==expected

def test_random_catalog_reference_both_branches():
 rng=np.random.default_rng(11);sets=[rng.integers(0,200,128).tolist() for _ in range(70)];c=Catalog(sets)
 a=np.arange(8);p=np.arange(8,16)
 for size in [10,1000]:
  neg=rng.integers(0,70,(8,size));out=c.ranks(a,p,neg)
  for i in range(8):
   x=set(sets[a[i]]);y=set(sets[p[i]]);sp=len(x&y)/len(x|y)
   assert out[i]==1+sum(len(x&set(sets[j]))/len(x|set(sets[j]))>sp for j in neg[i])

def test_fss_128_hamming_positive_tie():
 w=np.array([[0,0],[1,0],[0,1],[3,7],[2**64-1,2**64-1]],dtype=np.uint64);a=np.array([0,4]);p=np.array([1,3]);n=np.array([[0,0,2,3],[0,1,3,4]])
 def d(i,j):return sum((int(x)^int(y)).bit_count() for x,y in zip(w[i],w[j]))
 expected=[1+sum(d(x,y)<d(x,z) for y in nn) for x,z,nn in zip(a,p,n)]
 assert fss_ranks(w,a,p,n,1).tolist()==expected==fss_ranks(w,a,p,n,4).tolist()
