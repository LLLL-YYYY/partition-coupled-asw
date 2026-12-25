"""Direct unrestricted-q=2 global pair certificate for original 40k ALOI.
All chosen full blocks are independently reconstructed and matched to recorded SHA.
Anchor sequence predeclared seed, nearest neighbor selected without labels.
Candidate wins/losses all retained. No fixed-k assumption.
"""
import ctypes,hashlib,json,time,sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from collections import OrderedDict
Q=1<<30
lib=ctypes.CDLL(str(Path('sparse_pair40k_lib05.so').resolve()))
ptr=lambda d:np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS')
lib.pair_bound.argtypes=[ptr(np.float32),ptr(np.float32),*[ctypes.c_int]*4,ptr(np.int64)]
lib.pair_bound.restype=ctypes.c_int
def exact_pair(d,e,i,j,q=2):
 a=np.empty(5,np.int64);assert lib.pair_bound(d,e,len(d),i,j,q,a)==0;return a.tolist()
def checks():
 from fractions import Fraction as F
 from size_pair_cert import exact_pair as pp
 rng=np.random.default_rng(6205)
 c=0
 for n in range(4,19):
  for _ in range(15):
   D=rng.choice(np.array([0,1e-10,.01,.1,.2,1,4],np.float32),(n,n));D=np.triu(D,1);D=D+D.T
   i,j=rng.choice(n,2,replace=False).tolist()
   a=exact_pair(D[i],D[j],i,j)
   r=pp(D,[(i,j)],2,0,F(0))['pairs'][0]
   assert a==[r[x] for x in ['ui','uj','same','different','penalty']],(a,r)
   c+=1
 print('PASS',c)
def run(view,cap):
 root=Path('aloi_blocks_'+view);m=json.load(open(f'aloi_fast_stream_{view}.json'));X=np.load(root/'X.npy');n=len(X);assert hashlib.sha256(X.tobytes()).hexdigest()==m['X_sha'];assert n==40000
 cache=OrderedDict();verified={};q=2
 from exact_cityblock05 import ExactCityblock
 fast=ExactCityblock(X) if len(sys.argv)>3 and sys.argv[3]=='accel' else None
 def get(i):
  t=(i//64)*64
  if t in cache:cache.move_to_end(t);return cache[t][i-t]
  D=fast.block(t,64) if fast is not None else cdist(X[t:t+64],X,metric='cityblock').astype(np.float32);D[np.arange(len(D)),t+np.arange(len(D))]=0
  h=hashlib.sha256(D.tobytes()).hexdigest();assert h==m['block_hashes'][t//64];verified[t]=h
  if len(cache)>=8:cache.popitem(last=False)
  cache[t]=D;return D[i-t]
 totals=np.concatenate([np.load(t)['tot'][:,2] for t in sorted(root.glob('block_*.npz'))]);assert len(totals)==n and int(totals.sum())==m['old2_upper']
 rng=np.random.default_rng(62052026);anchors=rng.permutation(n)[:cap]
 rows=[];seen=set();st=time.perf_counter()
 for z,i0 in enumerate(anchors):
  i=int(i0);d=get(i)
  # nearest exact float32 row other than self; stable smallest index in ties.
  j=int(np.argmin(np.where(np.arange(n)==i,np.inf,d)))
  key=tuple(sorted((i,j)))
  if key in seen:continue
  seen.add(key);e=get(j)
  ui,uj,sa,di,p=exact_pair(d,e,i,j,q)
  assert (ui,uj)==(int(totals[i]),int(totals[j]))
  rows.append(dict(i=i,j=j,ui=ui,uj=uj,same=sa,different=di,penalty=p))
  if z%16==0:print(view,z,cap,'candidates',len(rows),'positive',sum(r['penalty']>0 for r in rows),'elapsed',time.perf_counter()-st,flush=True)
 used=set();sel=[]
 for r in sorted(rows,key=lambda z:(-z['penalty'],z['i'],z['j'])):
  i,j=r['i'],r['j']
  if r['penalty']>0 and i not in used and j not in used:used.update([i,j]);sel.append(r)
 loss=sum(r['penalty'] for r in sel);ub=int(totals.sum())-loss;den=n*Q
 o=dict(view=view,cap=cap,q=q,k=None,n=n,seed=62052026,anchor_count=len(anchors),candidates=rows,selected=sel,loss=loss,upper_num=ub,den=den,upper=ub/den,original_lower_num=m['old2_lower'],original_upper_num=m['old2_upper'],strict=ub<m['old2_lower'],block_hashes=verified,seconds=time.perf_counter()-st)
 json.dump(o,open(f'aloi_sparse_pair_{view}_{cap}.json','w'),indent=2);print('COMPLETE',{k:v for k,v in o.items() if k not in ('candidates','selected','block_hashes')})
if __name__=='__main__':
 if sys.argv[1]=='check':checks()
 else:run(sys.argv[1],int(sys.argv[2]))
