"""Certified histogram band count dual, exact integer outward evaluation.
All bins partition sorted rank space; bin ids only propose ordering; C++ checks."""
import numpy as np,ctypes,time,json,sys,hashlib
from pathlib import Path
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist,squareform
from original_protocol import load,ref
from streaming_count import float_eval,integer_eval,Q
from silhouette_upper_bound import upper_bound_samples
lib=ctypes.CDLL(str(Path('hist_band_lib04.so').resolve()))
ptr=lambda d:np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS')
for f,dt in [(lib.bands64,np.float64),(lib.bands32,np.float32)]:
 f.argtypes=[ptr(dt),*[ctypes.c_int]*6,*[ptr(np.int32)]*4];f.restype=ctypes.c_int
def build(D,n,offset,q,legal,bins=512):
 A=np.empty((len(D),bins+1),np.int32);B=np.empty_like(A);U=np.empty_like(A);ln=np.empty(len(D),np.int32)
 fn=lib.bands64 if D.dtype==np.float64 else lib.bands32
 assert fn(D,len(D),n,offset,q,legal,bins,A,B,U,ln)==0
 mask=np.arange(bins+1)[None,:]<ln[:,None]
 return A[mask],B[mask],U[mask],ln
def evaluate(A,B,U,ptr,k,n):
 def f(l):return (float_eval(B if l>=0 else A,U,ptr,l)+l*Q*k)/(n*Q)
 opt=minimize_scalar(f,bounds=(-n*n,n*n),method='bounded',options={'xatol':1e-8})
 vals=[]
 for l in (0,round(opt.x*(1<<20))):
  L=int(l)*(Q>>20);assert n*(Q+abs(L))<2**62
  vals.append((int(integer_eval(B if l>=0 else A,U,ptr,L))+L*k,l))
 b,l=min(vals);return b,l
def run(D,k,q,bins=512):
 n=len(D);legal=n-(k-1)*q;A,B,V,lens=build(D,n,0,q,legal,bins)
 p=np.r_[0,np.cumsum(lens,dtype=np.int64)];b,l=evaluate(A,B,V,p,k,n)
 return dict(n=n,k=k,q=q,den=n*Q,ub=b,ub_value=b/(n*Q),price_num=l,price_den=1<<20,bands=len(V),bins=bins)
def checks():
 # arbitrary exact dyadic rows; validate each band upper against direct exact scores
 rng=np.random.default_rng(55);num=0
 from fractions import Fraction as F
 for n in range(4,45):
  D=rng.choice(np.array([0,.01,.02,.1,.2,1.,2.,7.]),(n,n));np.fill_diagonal(D,0)
  for q,k in [(1,2),(2,2),(1,3)]:
   legal=n-(k-1)*q
   A,B,U,lens=build(D,n,0,q,legal,8);ptr=np.r_[0,lens.cumsum()]
   def ceil(x):return -((-x.numerator)//x.denominator)
   for i in range(n):
    v=sorted(F(float(d)) for j,d in enumerate(D[i]) if j!=i)
    for j in range(ptr[i],ptr[i+1]):
     for s in range(int(A[j]),int(B[j])+1):
      if s==1:x=0
      else:
       a=sum(v[:s-1])/(s-1);b=sum(v[s-1:])/(n-s);x=(b-a)/max(a,b) if max(a,b) else F(0)
      assert F(int(U[j]),Q)>=x
      num+=1
 print('PASS',num,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='check':checks();exit()
 name=sys.argv[1];X,metric=load(name);D=squareform(pdist(X,metric=metric));k,q,*_=ref[name];D=np.ascontiguousarray(D)
 run(D,k,q);upper_bound_samples(D,m=q);ta=[];tb=[]
 for _ in range(3):
  st=time.perf_counter();a=run(D,k,q);ta.append(time.perf_counter()-st)
  st=time.perf_counter();b=float(upper_bound_samples(D,m=q).mean());tb.append(time.perf_counter()-st)
 a.update(name=name,author=b,ratio=float(np.median(ta)/np.median(tb)),ours_secs=ta,author_secs=tb,D_sha=hashlib.sha256(D.tobytes()).hexdigest());json.dump(a,open(f'hist_band_{name}.json','w'),indent=2);print(name,a['ub_value'],b,a['ratio'],len(ta),flush=True)
