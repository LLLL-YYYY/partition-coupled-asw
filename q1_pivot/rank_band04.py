"""Rank-band conservative count dual. Multiselect, no row full sorting.
This is a speed experiment and not in the paper unless it wins."""
import numpy as np,time,json,sys,hashlib
from fractions import Fraction as F
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist,squareform
from original_protocol import load,ref
from cross_mass_cert import Q,ratio_grid,ceilfrac
from silhouette_upper_bound import upper_bound_samples

def makebands(n,q,k):
 hi=n-(k-1)*q;assert q<=hi
 e={q,hi+1}
 if q<=1:e.add(2)
 # separate singleton and geometric near both ends, deterministic
 z=2
 while z<n:
  for w in (z,n-z+1):
   if q<w<=hi:e.add(w)
  z=max(z+1,(5*z+3)//4)
 e=sorted(e);return np.array(e[:-1]),np.array(e[1:])-1

def band(D,k,q,block=128):
 n=len(D);A,B=makebands(n,q,k)
 ii=np.flatnonzero(A>=2)
 V=np.zeros((n,len(A)),dtype=np.int64)
 for l in range(0,n,block):
  d=D[l:l+block]
  lo=np.floor(np.ldexp(d,24)).astype(np.int64);hi=np.ceil(np.ldexp(d,24)).astype(np.int64)
  assert n*n*max(1.,float(d.max()))*2.**24<2.**60
  # includes an exact self zero, so the first A entries sum A-1 off-diagonal minima
  t=A[ii]-1;r=n-B[ii]
  pl=np.partition(lo,A[ii]-1,axis=1).cumsum(1)
  ph=np.partition(hi,B[ii]-1,axis=1).cumsum(1)
  ap=pl[:,A[ii]-1]*r
  bp=(ph[:,-1,None]-ph[:,B[ii]-1])*t
  V[l:l+len(d),ii]=ratio_grid(bp-ap,np.maximum(ap,bp),True)
 def f(x):
  ss=B if x>=0 else A
  return (V-x*Q/ss).max(1).sum()/(n*Q)+x*k/n
 opt=minimize_scalar(f,bounds=(-n*n,n*n),method='bounded')
 vals=[]
 for x in [0,round(opt.x*(1<<20))]:
  l=F(x,1<<20);ss=B if x>=0 else A
  sh=np.asarray([ceilfrac(-l*Q/int(s)) for s in ss],dtype=np.int64)
  v=int((V+sh).max(1).sum(dtype=np.int64))+ceilfrac(l*Q*k)
  vals.append((v,x))
 ub,x=min(vals);return dict(ub=ub,den=n*Q,ub_value=ub/(n*Q),price=str(F(x,1<<20)),bands=list(zip(A.tolist(),B.tolist())))
if __name__=='__main__':
 name=sys.argv[1];X,metric=load(name);D=squareform(pdist(X,metric=metric));k,q,*_=ref[name];a=band(D,k,q);upper_bound_samples(D,m=q)
 ta=[];tb=[]
 for repeat in range(3):
  st=time.perf_counter();r=band(D,k,q);ta.append(time.perf_counter()-st)
  st=time.perf_counter();old=float(upper_bound_samples(D,m=q).mean());tb.append(time.perf_counter()-st)
  assert a==r
 r.update(name=name,k=k,q=q,n=len(D),D_sha=hashlib.sha256(D.tobytes()).hexdigest(),author=old,ours_secs=ta,author_secs=tb,ratio=float(np.median(ta)/np.median(tb)))
 json.dump(r,open('rank_band_'+name+'.json','w'),indent=2);print(name,r['ub_value'],old,r['ratio'],len(r['bands']),flush=True)
