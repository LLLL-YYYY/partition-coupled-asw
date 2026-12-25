"""40k reference notebook sample, exact rowwise streaming on its float32 distances.
Known k=1000,q=2 (published FastMSC setting), not an unrestricted-k claim."""
import numpy as np,pandas as pd,json,sys,time,hashlib,resource
from scipy.spatial.distance import cdist
from scipy.optimize import minimize_scalar
from aloi_phase04 import load
from streaming_count import lib,float_eval,integer_eval,Q
from cross_mass_cert import ratio_grid
from silhouette_upper_bound.utils import _row_f

def run(view):
 t0=time.perf_counter();df=load(view);df=df.groupby('class',group_keys=False).apply(lambda g:g.sample(n=40,random_state=42)).reset_index(drop=True)
 d=125 if view=='5x5x5' else 504
 X=df.iloc[:,:d].to_numpy(dtype=np.float32); del df
 n=len(X);assert n==40000
 k=1000;q=2;legal=n-(k-1)*q;block=32;N=n-1
 S=[];U=[];ptr=[0];old1=old2=low1=low2=legal_lower=0;h=hashlib.sha256();h64=hashlib.sha256()
 st=time.perf_counter()
 for i in range(0,n,block):
  D32=cdist(X[i:i+block],X,metric='cityblock').astype(np.float32)
  for j in range(len(D32)):D32[j,i+j]=0
  h.update(memoryview(D32));D=D32.astype(np.float64);h64.update(memoryview(D))
  assert n*n*max(1.,float(D.max()))*2**24 <2**60
  p=np.cumsum(np.sort(np.floor(np.ldexp(D,24)).astype(np.int64),axis=1),axis=1)
  r=np.cumsum(np.sort(np.ceil(np.ldexp(D,24)).astype(np.int64),axis=1),axis=1)
  t=np.arange(1,n-1,dtype=np.int64)
  a=p[:,1:-1]*(N-t);b=(r[:,-1,None]-r[:,1:-1])*t
  V=ratio_grid(b-a,np.maximum(a,b),True)
  old1+=int(np.maximum(0,V.max(1)).sum(dtype=np.int64))
  old2+=int(V[:,:n-3].max(1).sum(dtype=np.int64)) # s=2..n-2 inclusive
  a=r[:,1:-1]*(N-t);b=(p[:,-1,None]-p[:,1:-1])*t
  W=ratio_grid(b-a,np.maximum(a,b),False)
  low1+=int(np.maximum(0,W.max(1)).sum(dtype=np.int64));low2+=int(W[:,:n-3].max(1).sum(dtype=np.int64))
  legal_lower+=int(W[:,:legal-1].max(1).sum(dtype=np.int64))
  v=np.ascontiguousarray(V[:,:legal-1],dtype=np.int32)
  hs=np.empty_like(v);hu=np.empty_like(v);lens=np.empty(len(v),dtype=np.int32)
  lib.hulls(v,len(v),v.shape[1],q,hs,hu,lens)
  mask=np.arange(v.shape[1])[None,:]<lens[:,None];S.append(hs[mask]);U.append(hu[mask])
  for l in lens:ptr.append(ptr[-1]+int(l))
  if i//block%50==0:
   print(view,'rows',i+len(v),n,'hull',ptr[-1],'seconds',time.perf_counter()-st,'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
 S=np.concatenate(S);U=np.concatenate(U);ptr=np.array(ptr,dtype=np.int64);den=n*Q
 def f(l):return (float_eval(S,U,ptr,l)+l*Q*k)/den
 opt=minimize_scalar(f,bounds=(-n*n,n*n),method='bounded',options={'xatol':1e-8});vals=[]
 for l in [0,round(opt.x*(1<<20))]:
  L=int(l)*(Q>>20);assert n*(Q+abs(L))<2**62
  ub=int(integer_eval(S,U,ptr,L))+L*k;vals.append((ub,l))
 ub,l=min(vals)
 out=dict(view=view,n=n,d=d,k=k,q=q,den=den,old1_upper=old1,old1_lower=low1,old2_upper=old2,old2_lower=low2,legal_lower=legal_lower,ub=ub,ub_value=ub/den,strict=ub<legal_lower,price_num=l,price_den=1<<20,hull_lines=len(S),dense_lines=n*(legal-q+1),hull_ratio=len(S)/(n*(legal-q+1)),matrix_float32_sha=h.hexdigest(),matrix_promoted_float64_sha=h64.hexdigest(),X_sha=hashlib.sha256(X.tobytes()).hexdigest(),seconds=time.perf_counter()-st,total_seconds=time.perf_counter()-t0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 json.dump(out,open(f'aloi_stream_{view}.json','w'),indent=2);print('COMPLETE',out,flush=True)
if __name__=='__main__':run(sys.argv[1])
