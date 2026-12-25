"""Resumable exact 40k ALOI count pipeline. Each block saved with D hash.
Float32 dissimilarities match the author notebook's cityblock cast."""
import ctypes,numpy as np,sys,time,json,hashlib,resource,pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist
from scipy.optimize import minimize_scalar
from aloi_phase04 import load
from streaming_count import float_eval,integer_eval,Q
from fractions import Fraction
lib=ctypes.CDLL(str(Path('aloi_hull_fast.so').resolve()))
p=lambda dt:ctypeslib.ndpointer(dtype=dt,flags='C_CONTIGUOUS')
ctypeslib=np.ctypeslib
lib.process.argtypes=[p(np.float32),ctypes.c_int,ctypes.c_int,ctypes.c_int,p(np.int32),p(np.int32),p(np.int32),p(np.int64)];lib.process.restype=ctypes.c_int

def process(D,legal):
 n=D.shape[1];b=len(D);S=np.empty((b,legal-1),np.int32);U=np.empty_like(S);lens=np.empty(b,np.int32);tot=np.empty((b,5),np.int64)
 assert lib.process(D,b,n,legal,S,U,lens,tot)==0
 mask=np.arange(legal-1)[None,:]<lens[:,None];return S[mask],U[mask],lens,tot

def check():
 # brute exact independent row scores and exact line envelope evaluation
 rng=np.random.default_rng(76);calls=0
 for n in [4,5,8,19,64,100]:
  for _ in range(30):
   D=rng.choice(np.array([0,1e-10,1e-6,.05,.5,1.,2.0],np.float32),(4,n));D[:,0]=0
   legal=n-2;S,U,lens,tot=process(D,legal);ptr=np.r_[0,np.cumsum(lens)]
   for i,row in enumerate(D):
    ls=[];hs=[]
    for d in sorted(row):
     a,b=float(d).as_integer_ratio();a*=1<<24;ls.append(a//b);hs.append(-((-a)//b))
    l=np.cumsum(ls).tolist();h=np.cumsum(hs).tolist();up=[];dn=[]
    for s in range(2,n):
     t=s-1;r=n-s;a=l[t]*r;b=(h[-1]-h[t])*t;up.append(-((-((b-a)*Q))//max(a,b)) if max(a,b) else 0)
     a=h[t]*r;b=(l[-1]-l[t])*t;dn.append((b-a)*Q//max(a,b) if max(a,b) else 0)
    assert tot[i].tolist()==[max(0,max(up)),max(0,max(dn)),max(up[:-1]),max(dn[:-1]),max(dn[:legal-1])]
    for price in [-7*Q,0,Q,7*Q]:
     y=max(a-price//s for a,s in zip(up[:legal-1],range(2,legal+1)))
     v=max(int(U[j])-price//int(S[j]) for j in range(ptr[i],ptr[i+1]))
     assert y==v;calls+=1
 print('PASS',calls,flush=True)

def run(view):
 # parse precisely as reference. Cache extracted float32 X separately.
 folder=Path('aloi_blocks_'+view);folder.mkdir(exist_ok=True)
 xp=folder/'X.npy'
 if xp.exists():X=np.load(xp)
 else:
  df=load(view);df=df.groupby('class',group_keys=False).apply(lambda g:g.sample(n=40,random_state=42)).reset_index(drop=True);d=125 if view=='5x5x5' else 504;X=df.iloc[:,:d].to_numpy(dtype=np.float32);del df;np.save(xp,X)
 n,d=X.shape;assert n==40000;k=1000;q=2;legal=n-(k-1)*q;block=64
 assert not (Path(f'aloi_fast_stream_{view}.json').exists() and json.load(open(f'aloi_fast_stream_{view}.json')).get('candidate_hi',legal)!=legal), 'Existing conservative certificate retained; use fresh folder to recompute tighter size cap.'
 st=time.perf_counter();part=[]
 for i in range(0,n,block):
  f=folder/f'block_{i:05d}.npz'
  if not f.exists():
   D=cdist(X[i:i+block],X,metric='cityblock').astype(np.float32)
   for j in range(len(D)):D[j,i+j]=0
   S,U,lens,tot=process(D,legal)
   tmp=f.with_suffix('.tmp.npz');np.savez(tmp,S=S,U=U,lens=lens,tot=tot,hash=hashlib.sha256(D.tobytes()).hexdigest());tmp.rename(f)
  if i//block%20==0:print(view,i+min(block,n-i),n,'seconds',time.perf_counter()-st,'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
  part.append(f)
 S=[];U=[];ptr=[0];tot=np.zeros(5,np.int64);hs=[]
 for f in part:
  z=np.load(f);S.append(z['S']);U.append(z['U']);tot+=z['tot'].sum(0);hs.append(str(z['hash']))
  for x in z['lens']:ptr.append(ptr[-1]+int(x))
 S=np.concatenate(S);U=np.concatenate(U);ptr=np.asarray(ptr,np.int64);den=n*Q
 def obj(l):return (float_eval(S,U,ptr,l)+l*Q*k)/den
 opt=minimize_scalar(obj,bounds=(-n*n,n*n),method='bounded',options={'xatol':1e-8})
 a=[]
 for l in (0,round(opt.x*(1<<20))):
  L=int(l)*(Q>>20);assert n*(Q+abs(L))<2**62
  a.append((int(integer_eval(S,U,ptr,L))+L*k,l))
 b,l=min(a)
 out=dict(view=view,n=n,d=d,k=k,q=q,candidate_hi=legal,true_legal_hi=legal,den=den,old1_upper=int(tot[0]),old1_lower=int(tot[1]),old2_upper=int(tot[2]),old2_lower=int(tot[3]),legal_lower=int(tot[4]),ub=b,ub_value=b/den,strict=b<int(tot[4]),price_num=l,price_den=1<<20,hull_lines=len(S),dense_lines=n*(legal-1),hull_ratio=len(S)/(n*(legal-1)),block_hashes=hs,X_sha=hashlib.sha256(X.tobytes()).hexdigest(),seconds=time.perf_counter()-st,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 json.dump(out,open(f'aloi_fast_stream_{view}.json','w'),indent=2);print('COMPLETE',out['ub_value'],out['strict'],out['seconds'],out['hull_ratio'],out['rss_kib'],flush=True)

if __name__=='__main__':
 if sys.argv[1]=='check':check()
 else:run(sys.argv[1])
