"""Reassociation-safe exact Manhattan distances for these ALOI features.
No general float32 distance-equivalence claim. Fall back to original cdist if
the input-grid preconditions fail. Compare every produced block to exact
source-matrix SHA before it is used in a certificate."""
import ctypes, numpy as np, hashlib, time,sys
from pathlib import Path
from scipy.spatial.distance import cdist
lib=ctypes.CDLL(str(Path('exact_cityblock_lib05.so').resolve()))
ptr=lambda d:np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS')
lib.distance.argtypes=[ptr(np.float64),*[ctypes.c_int]*4,ptr(np.float32)]
lib.distance.restype=None
class ExactCityblock:
 def __init__(self,X):
   assert X.dtype==np.float32 and X.ndim==2
   self.X=X;self.Y=None;self.proof=None
   # Each float32 d is an integer in the grid 2^(-scale) derived by frexp.
   if not np.all(np.isfinite(X)):return
   positive=np.abs(X[X!=0])
   e=int(np.min(np.frexp(positive)[1])) if len(positive) else 0
   scale=max(0,24-e)
   if scale>900:return
   Y=np.ascontiguousarray(X,dtype=np.float64)
   z=np.ldexp(Y,scale)
   if not np.all(np.isfinite(z)) or not np.all(z==np.floor(z)):return
   M=int(np.max(np.abs(z)))
   bound=2*M*X.shape[1]
   if bound>2**53:return
   self.Y=Y;self.proof=dict(scale=scale,max_abs_scaled=M,max_scaled_partial_sum=bound,exact_limit=2**53)
 def block(self,i,b):
   n,d=self.X.shape;rows=min(b,n-i)
   if self.Y is None:return cdist(self.X[i:i+rows],self.X,metric='cityblock').astype(np.float32)
   D=np.empty((rows,n),np.float32)
   lib.distance(self.Y,n,d,i,rows,D)
   return D
if __name__=='__main__':
 import json
 for view in ('5x5x5','14x6x6'):
  X=np.load(f'aloi_blocks_{view}/X.npy');c=ExactCityblock(X);assert c.proof
  ta=[];tb=[];hs=[]
  for p in [0,1280,6400]:
   t=time.perf_counter();D=c.block(p,64);ta.append(time.perf_counter()-t)
   t=time.perf_counter();E=cdist(X[p:p+64],X,metric='cityblock').astype(np.float32);tb.append(time.perf_counter()-t)
   assert np.array_equal(D,E);hs.append(hashlib.sha256(D.tobytes()).hexdigest())
  o=dict(view=view,grid_proof=c.proof,paired_new_seconds=ta,paired_reference_seconds=tb,ratio=float(np.median(ta)/np.median(tb)),sample_hashes=hs,warning='Contended exploratory timing only; exact equality tested on 3 blocks')
  print(o,flush=True);json.dump(o,open(f'exact_cityblock_pilot_{view}.json','w'),indent=2)
