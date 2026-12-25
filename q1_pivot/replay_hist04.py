"""Independent sorted exact endpoint replay of histogram intervals.
Does not trust bin membership, bin sums, or floating price selection."""
import numpy as np,json,sys,hashlib,time
from scipy.spatial.distance import pdist,squareform
from original_protocol import load
from hist_band04 import build
from fractions import Fraction as F
Q=1<<30
def cd(a,b):return -((-a)//b)
def replay(name):
 st=time.perf_counter();r=json.load(open('hist_band_'+name+'.json'));X,metric=load(name);D=np.ascontiguousarray(squareform(pdist(X,metric=metric)));n=len(D)
 assert hashlib.sha256(D.tobytes()).hexdigest()==r['D_sha'];k,q=r['k'],r['q'];legal=n-(k-1)*q
 A,B,U,lens=build(D,n,0,q,legal,r['bins']);ptr=np.r_[0,np.cumsum(lens)]
 l=F(r['price_num'],r['price_den']);prices=[0]+[cd(-l.numerator*Q,l.denominator*s) for s in range(1,n)]
 cert=ind=0
 for i,row in enumerate(D):
  lo=[];hi=[]
  for j,d in enumerate(row):
   if j==i:continue
   a,b=float(d).as_integer_ratio();a*=1<<24;lo.append(a//b);hi.append(cd(a,b))
  p=[0];h=[0]
  for v in sorted(lo):p.append(p[-1]+v)
  for v in sorted(hi,reverse=True):h.append(h[-1]+v)
  amax=bmax=-10**40;last=q-1
  for j in range(ptr[i],ptr[i+1]):
   a,b,u=map(int,(A[j],B[j],U[j]));assert a==last+1 and a<=b<=legal;last=b
   if a==1:assert b==1;v=0
   else:
    aa=p[a-1]*(n-b);bb=h[n-b]*(a-1);v=cd((bb-aa)*Q,max(aa,bb)) if max(aa,bb) else 0
   assert v<=u,(name,i,a,b,v,u)
   sh=prices[b if l>=0 else a];amax=max(amax,u+sh);bmax=max(bmax,v+sh)
  assert last==legal
  cert+=amax;ind+=bmax
 offset=cd(l.numerator*Q*k,l.denominator);cert+=offset;ind+=offset
 assert cert==r['ub'] and ind<=cert
 out=dict(name=name,bands=len(U),certificate=cert,independent_upper=ind,same=True,den=n*Q,secs=time.perf_counter()-st)
 json.dump(out,open('hist_replay_'+name+'.json','w'),indent=2);print(out,flush=True)
if __name__=='__main__':replay(sys.argv[1])
