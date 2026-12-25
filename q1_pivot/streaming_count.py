"""Memory-bounded exact row hulls of integer-grid silhouette intercepts.
The data define supplied binary64 dissimilarity via scipy cdist Euclidean.
Float lambda only proposal; rational dyadic price evaluated over exact hull.
"""
import ctypes,numpy as np,time,json,os,sys,resource,hashlib
from scipy.spatial.distance import cdist
from scipy.optimize import minimize_scalar
from sklearn.datasets import make_blobs
from cross_mass_cert import ratio_grid,Q
from numba import njit
lib=ctypes.CDLL(os.path.abspath('hull_exact.so'))
p=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
lib.hulls.argtypes=[p,ctypes.c_int,ctypes.c_int,ctypes.c_int,p,p,p];lib.hulls.restype=ctypes.c_int
@njit
def float_eval(S,U,ptr,l):
 v=0.
 for i in range(len(ptr)-1):
  mx=-1e300
  for j in range(ptr[i],ptr[i+1]):mx=max(mx,float(U[j])-l*Q/S[j])
  v+=mx
 return v
@njit
def integer_eval(S,U,ptr,L):
 # L = lambda*Q exactly integer because dyadic lambda denominator 2^20.
 v=np.int64(0)
 for i in range(len(ptr)-1):
  mx=np.int64(-2**62)
  for j in range(ptr[i],ptr[i+1]):
   # ceil(-L/s) = -floor(L/s), Python/numba integer floor division
   a=np.int64(U[j])-L//np.int64(S[j]);mx=max(mx,a)
  v+=mx
 return v
def build(X,k,q=1,block=64):
 n=len(X);N=n-1;hi=n-(k-1)*q;start=time.perf_counter()
 S=[];U=[];ptr=[0];old=0;legal=0;totallens=0;step=[];hasher=hashlib.sha256()
 for i in range(0,n,block):
  D=cdist(X[i:i+block],X,metric='euclidean').astype(np.float64)
  assert np.all(np.isfinite(D)) and np.all(D>=0)
  for j in range(len(D)):D[j,i+j]=0
  hasher.update(memoryview(D))
  assert n*n*max(1.,float(D.max()))*2**24 < 2**62
  lo=np.floor(np.ldexp(D,24)).astype(np.int64);hiD=np.ceil(np.ldexp(D,24)).astype(np.int64)
  p=np.cumsum(np.sort(lo,axis=1),axis=1);h=np.cumsum(np.sort(hiD,axis=1),axis=1)
  TH=h[:,-1];t=np.arange(1,n-1);a=p[:,1:-1]*(N-t);b=(TH[:,None]-h[:,1:-1])*t
  # ratio_grid may generate one-ulp overbound at exact positive values. valid.
  uu=np.c_[np.zeros(len(D),dtype=np.int64),ratio_grid(b-a,np.maximum(a,b),True)]
  old+=int(uu[:,q-1:n-q].max(1).sum(dtype=np.int64))
  v=np.ascontiguousarray(uu[:,q-1:hi],dtype=np.int32);legal+=int(v.max(1).sum(dtype=np.int64))
  hs=np.empty_like(v);hu=np.empty_like(v);lens=np.empty(len(v),dtype=np.int32)
  lib.hulls(v,len(v),v.shape[1],q,hs,hu,lens)
  mask=np.arange(v.shape[1])[None,:]<lens[:,None];S.append(hs[mask]);U.append(hu[mask])
  for l in lens:ptr.append(ptr[-1]+int(l))
  if i//block%50==0:print('rows',i,len(X),'hull avg',ptr[-1]/(i+len(v)),flush=True)
 S=np.concatenate(S);U=np.concatenate(U);ptr=np.array(ptr,dtype=np.int64)
 # proposal; cost of exact evaluator must fit int64 (we also calculate bound in Python).
 def f(l):return (float_eval(S,U,ptr,l)+l*Q*k)/(n*Q)
 opt=minimize_scalar(f,bounds=(-n*n,n*n),method='bounded',options={'xatol':1e-8});ls=[0,round(opt.x*(1<<20))]
 outcomes=[]
 for l in ls:
  L=int(l)*(Q>>20)
  assert n*(Q+abs(L))<2**62
  ub=int(integer_eval(S,U,ptr,L))+L*k
  outcomes.append((ub,l))
 best,l=min(outcomes)
 return dict(n=n,d=X.shape[1],k=k,q=q,den=n*Q,author_grid=old/(n*Q),legal_grid=legal/(n*Q),cert=best,cert_value=best/(n*Q),price_num=l,price_den=1<<20,hull_lines=len(S),dense_lines=n*(hi-q+1),hull_ratio=len(S)/(n*(hi-q+1)),secs=time.perf_counter()-start,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,D_sha=hasher.hexdigest())
if __name__=='__main__':
 spec=[(400,64,5,6),(400,64,2,2),(400,128,7,3),(1000,300,5,2),(10000,32,20,2),(10000,1024,20,4)]
 idx=int(sys.argv[1]);n,d,k,s=spec[idx];X,y=make_blobs(n_samples=n,n_features=d,centers=k,cluster_std=s,random_state=0)
 r=build(X,k,1);r['cluster_std']=s
 json.dump(r,open('stream_synth_'+str(idx)+'.json','w'),indent=2);print(r,flush=True)
