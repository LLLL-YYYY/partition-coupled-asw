"""Same-matrix 40k histogram bound; exact dyadic-guarded vectorized cityblock.
Full block SHA checks against separately constructed scipy reference matrix.
Both bound methods share D. Predeclared 32-block source-distance timing
paired and alternated; no extrapolation to full original distance runtime.
"""
import time,json,hashlib,resource,sys,os,fcntl
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from numba import njit
from silhouette_upper_bound.utils import _row_f
from hist_band04 import build,evaluate,Q
from cross_mass_cert import ratio_grid
from exact_cityblock05 import ExactCityblock
@njit
def author_rows(S,n,q):
 out=np.empty(len(S),np.float64)
 for i in range(len(S)):out[i]=_row_f(S[i],q,n)
 return out
def run(view):
 src=Path('aloi_blocks_'+view);X=np.load(src/'X.npy');n,d=X.shape;k,q=1000,2;legal=n-(k-1)*q;block=64
 exact=json.load(open(f'aloi_fast_stream_{view}.json'));assert hashlib.sha256(X.tobytes()).hexdigest()==exact['X_sha'];assert n==40000
 folder=Path('aloi_hist_accel_blocks_'+view);folder.mkdir(exist_ok=True)
 lock=open(folder/'.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 t0=time.perf_counter();cb=ExactCityblock(X);assert cb.proof;setup=time.perf_counter()-t0
 rng=np.random.default_rng(20261225);sample=set(rng.choice((n+block-1)//block,32,replace=False).tolist())
 d0=cb.block(0,1);author_rows(np.sort(d0[:,1:],axis=1),n,q);A0,B0,U0,ln0=build(d0,n,0,q,legal);evaluate(A0,B0,U0,np.r_[0,ln0.cumsum()],k,1)
 st=time.perf_counter()
 for i in range(0,n,block):
  f=folder/f'block_{i:05d}.npz'
  if not f.exists():
   bi=i//block
   def refD():
    tt=time.perf_counter();E=cdist(X[i:i+block],X,metric='cityblock').astype(np.float32);return E,time.perf_counter()-tt
   refsec=-1
   if bi in sample and bi%2: E,refsec=refD()
   tt=time.perf_counter();D=cb.block(i,block);cdsec=time.perf_counter()-tt
   if bi in sample and not bi%2:E,refsec=refD()
   if bi in sample:assert np.array_equal(D,E);del E
   h=hashlib.sha256(D.tobytes()).hexdigest();assert h==exact['block_hashes'][bi]
   def base():
    tt=time.perf_counter();mask=np.ones(D.shape,bool);mask[np.arange(len(D)),i+np.arange(len(D))]=False
    S=np.sort(D[mask].reshape(len(D),n-1),axis=1);b=float(author_rows(S,n,q).sum());return b,time.perf_counter()-tt
   def ours():
    tt=time.perf_counter();a,b,v,ln=build(D,n,i,q,legal);return a,b,v,ln,time.perf_counter()-tt
   if bi%2:ref,bt=base();A,B,U,ln,ht=ours()
   else:A,B,U,ln,ht=ours();ref,bt=base()
   lo=np.floor(np.ldexp(D.astype(np.float64),24)).astype(np.int64)
   hi=np.ceil(np.ldexp(D.astype(np.float64),24)).astype(np.int64)
   aa=np.partition(hi,1,axis=1)[:,1]*(n-2);near=np.partition(lo,1,axis=1)[:,1];bb=lo.sum(1,dtype=np.int64)-near
   witness=int(ratio_grid(bb-aa,np.maximum(aa,bb),False).sum(dtype=np.int64))
   tmp=folder/f'.block_{i:05d}.{os.getpid()}.tmp.npz'
   np.savez(tmp,legal_witness=witness,A=A,B=B,U=U,lens=ln,ref=ref,base_seconds=bt,hist_seconds=ht,cd_seconds=cdsec,ref_cd_seconds=refsec,hash=h);tmp.replace(f)
  if i//block%20==0:print(view,i+min(block,n-i),n,time.perf_counter()-st,flush=True)
 A=[];B=[];U=[];ptr=[0];ref=bt=ht=dt=0.;w=0;ds=[];dref=[]
 for i in range(0,n,block):
  z=np.load(folder/f'block_{i:05d}.npz');assert str(z['hash'])==exact['block_hashes'][i//block]
  A.append(z['A']);B.append(z['B']);U.append(z['U'])
  for k0 in z['lens']:ptr.append(ptr[-1]+int(k0))
  w+=int(z['legal_witness']);ref+=float(z['ref']);bt+=float(z['base_seconds']);ht+=float(z['hist_seconds']);dt+=float(z['cd_seconds'])
  if float(z['ref_cd_seconds'])>=0:ds.append(float(z['cd_seconds']));dref.append(float(z['ref_cd_seconds']))
 A=np.concatenate(A);B=np.concatenate(B);U=np.concatenate(U);ptr=np.asarray(ptr,np.int64)
 tt=time.perf_counter();ub,p=evaluate(A,B,U,ptr,k,n);price_seconds=time.perf_counter()-tt;ht+=price_seconds;den=n*Q
 assert len(ds)==len(dref)==32
 out=dict(view=view,n=n,d=d,k=k,q=q,den=den,ub=ub,ub_value=ub/den,price_num=p,price_den=1<<20,old_author=ref/n,old_legal_witness_lower=w,strict_against_legal=ub<w,strict_against_original=ub<exact['old2_lower'],hist_bound_seconds=ht,author_bound_seconds=bt,shared_distance_seconds=dt,price_seconds=price_seconds,setup_seconds=setup,speed_ratio=ht/bt,total_with_distance_ratio=(ht+dt)/(bt+dt),bands=len(U),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,grid_proof=cb.proof,paired_distance_sample_blocks=sorted(sample),paired_distance_accel_seconds=ds,paired_distance_scipy_seconds=dref,sampled_distance_time_ratio=sum(ds)/sum(dref),blocks_folder=str(folder))
 json.dump(out,open(f'aloi_hist_accel_{view}.json','w'),indent=2);print('COMPLETE',view,ub/den,out['strict_against_legal'],ht,bt,dt,out['speed_ratio'],out['sampled_distance_time_ratio'],flush=True)
if __name__=='__main__':run(sys.argv[1])
