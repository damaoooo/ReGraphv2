"""Exact CPU ranking kernels; Catalog1 is set Jaccard, never positional equality."""
import ctypes,subprocess
from pathlib import Path
import numpy as np

def load():
 root=Path(__file__).resolve().parent;lib=root/'libexact_ranks.so'
 if not lib.exists() or lib.stat().st_mtime<(root/'exact_ranks.cpp').stat().st_mtime:
  subprocess.run(['g++','-O3','-std=c++17','-march=x86-64-v2','-fopenmp','-shared','-fPIC',str(root/'exact_ranks.cpp'),'-o',str(lib)],check=True)
 return ctypes.CDLL(str(lib))

def ptr(a):return ctypes.c_void_p(a.ctypes.data)
def i64(a):return np.ascontiguousarray(a,dtype=np.int64)

def fss_ranks(words,anchors,positive,negative,threads=4):
 words=np.ascontiguousarray(words,dtype=np.uint64);a,p,n=map(i64,[anchors,positive,negative]);out=np.empty(len(a),dtype=np.int32)
 load().fss_ranks(ptr(words),ptr(a),ptr(p),ptr(n),ctypes.c_int64(len(a)),ctypes.c_int64(n.shape[1]),ctypes.c_int(threads),ptr(out));return out

class Catalog:
 def __init__(self,sets):
  sets=[np.array(sorted(set(x)),dtype=np.uint64) for x in sets]
  if any(not len(x) or len(x)>128 for x in sets):raise ValueError('Invalid/unsupported Catalog signature')
  self.offsets=np.r_[0,np.cumsum([len(x) for x in sets])].astype(np.int64);self.values=np.concatenate(sets)
  _,inverse=np.unique(self.values,return_inverse=True);self.tokens=inverse.astype(np.int32);self.token_offsets=self.offsets
  order=np.argsort(self.tokens,kind='stable');self.inv_rows=np.repeat(np.arange(len(sets),dtype=np.int32),np.diff(self.offsets))[order]
  self.inv_offsets=np.r_[0,np.cumsum(np.bincount(self.tokens))].astype(np.int64)
 def ranks(self,anchors,positive,negative,threads=4):
  a,p,n=map(i64,[anchors,positive,negative]);out=np.empty(len(a),dtype=np.int32)
  arrays=[self.offsets,self.values,self.token_offsets,self.tokens,self.inv_offsets,self.inv_rows]
  load().catalog_ranks(*[ptr(x) for x in arrays],ctypes.c_int64(len(self.offsets)-1),ptr(a),ptr(p),ptr(n),ctypes.c_int64(len(a)),ctypes.c_int64(n.shape[1]),ctypes.c_int(threads),ptr(out));return out
