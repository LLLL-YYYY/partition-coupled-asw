"""Full same-matrix 40k streaming histogram count certificate versus author's
per-row implementation. Timing excludes common distance construction and
includes original per-row sorting. Fixed k=1000, q=2, NOT unrestricted-k."""
import numpy as np,time,json,hashlib,resource,sys
from pathlib import Path
from scipy.spatial.distance import cdist
from numba import njit
from silhouette_upper_bound.utils import _row_f
from hist_band04 import build,evaluate,Q
from cross_mass_cert import ratio_grid
@njit
def author_rows(S,n,q):
 out=np.empty(len(S),np.float64)
 for i in range(len(S)):out[i]=_row_f(S[i],q,n)
 return out
def go(view):
 src=Path('aloi_blocks_'+view);X=np.load(src/'X.npy');n,d=X.shape;k,q=1000,2;legal=n-(k-1)*q;block=64
 exact=json.load(open(f'aloi_fast_stream_{view}.json'));assert hashlib.sha256(X.tobytes()).hexdigest()==exact['X_sha']
 assert n==40000;folder=Path('aloi_hist_blocks_exact_'+view);folder.mkdir(exist_ok=True)
 # Warm actual author function and C++ implementation, and exact price compiler.
 d0=cdist(X[:1],X,metric='cityblock').astype(np.float32);d0[0,0]=0
 author_rows(np.sort(d0[:,1:],axis=1),n,q)
 A0,B0,U0,ln0=build(d0,n,0,q,legal);evaluate(A0,B0,U0,np.r_[0,ln0.cumsum()],k,1)
 st=time.perf_counter()
 for i in range(0,n,block):
  f=folder/f'block_{i:05d}.npz'
  if not f.exists():
   b0=time.perf_counter();D=cdist(X[i:i+block],X,metric='cityblock').astype(np.float32)
   for j in range(len(D)):D[j,i+j]=0
   cdsec=time.perf_counter()-b0
   h=hashlib.sha256(D.tobytes()).hexdigest();assert h==exact['block_hashes'][i//block]
   # Alternate ordering to avoid a fixed cache advantage.
   def base():
    tt=time.perf_counter()
    mask=np.ones(D.shape,bool);mask[np.arange(len(D)),i+np.arange(len(D))]=False
    S=np.sort(D[mask].reshape(len(D),n-1),axis=1);b=float(author_rows(S,n,q).sum());return b,time.perf_counter()-tt
   def ours():
    tt=time.perf_counter();a,b,v,ln=build(D,n,i,q,legal);return a,b,v,ln,time.perf_counter()-tt
   if i//block%2:ref,bt=base();A,B,U,ln,ht=ours()
   else:A,B,U,ln,ht=ours();ref,bt=base()
   # s=2 is a legal hypothetical row size; lower enclosure of its
   # score supplies a lower bound on the stronger legal row relaxation.
   # A self zero is sorted/partitioned out by taking second smallest.
   lo=np.floor(np.ldexp(D.astype(np.float64),24)).astype(np.int64)
   hi=np.ceil(np.ldexp(D.astype(np.float64),24)).astype(np.int64)
   a=np.partition(hi,1,axis=1)[:,1]*(n-2)
   near=np.partition(lo,1,axis=1)[:,1]
   b=lo.sum(1,dtype=np.int64)-near
   legal_witness=int(ratio_grid(b-a,np.maximum(a,b),False).sum(dtype=np.int64))
   tmp=f.with_suffix('.tmp.npz');np.savez(tmp,legal_witness=legal_witness,A=A,B=B,U=U,lens=ln,ref=ref,base_seconds=bt,hist_seconds=ht,cd_seconds=cdsec,hash=h);tmp.rename(f)
  if i//block%20==0:print(view,i+min(block,n-i),n,time.perf_counter()-st,flush=True)
 A=[];B=[];U=[];ptr=[0];ref=bt=ht=dt=0.;legal_witness=0
 for i in range(0,n,block):
  z=np.load(folder/f'block_{i:05d}.npz');assert str(z['hash'])==exact['block_hashes'][i//block]
  A.append(z['A']);B.append(z['B']);U.append(z['U'])
  for k0 in z['lens']:ptr.append(ptr[-1]+int(k0))
  legal_witness+=int(z['legal_witness']);ref+=float(z['ref']);bt+=float(z['base_seconds']);ht+=float(z['hist_seconds']);dt+=float(z['cd_seconds'])
 A=np.concatenate(A);B=np.concatenate(B);U=np.concatenate(U);ptr=np.asarray(ptr,np.int64)
 t=time.perf_counter();ub,p=evaluate(A,B,U,ptr,k,n);ht+=time.perf_counter()-t;den=n*Q
 out=dict(view=view,n=n,d=d,k=k,q=q,den=den,ub=ub,ub_value=ub/den,price_num=p,price_den=1<<20,old_author=ref/n,old_legal_witness_lower=legal_witness,strict_against_legal=ub<legal_witness,strict_against_original=ub<exact['old2_lower'],hist_bound_seconds=ht,author_bound_seconds=bt,shared_distance_seconds=dt,speed_ratio=ht/bt,total_with_distance_ratio=(ht+dt)/(bt+dt),bands=len(U),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 json.dump(out,open(f'aloi_hist_stream_{view}.json','w'),indent=2);print('COMPLETE',out,flush=True)
if __name__=='__main__':go(sys.argv[1])
