"""Equal-size co-membership + disjoint-size occupancy pair certificate.
Unrestricted number of clusters, min size q; fixed k optional. Sparse pair
prices are only proposals. Selected disjoint cuts independently replayed
with Python integer distance intervals. No solver bound trusted.
"""
import numpy as np,time,json,sys,hashlib
from numba import njit
from fractions import Fraction as F
from scipy.spatial.distance import pdist,squareform
from scipy.optimize import minimize_scalar
from original_protocol import load,ref
Q=1<<30
def cd(a,b):return -((-a)//b)
@njit
def fscore(a,b):
 d=max(a,b)
 return (b-a)/d if d>0 else 0.
@njit
def choices(P,total,ranks,D,i,j,lo,hi,l):
 n=len(D);v=D[i,j];r=ranks[i,j]
 ins=np.full(hi+1,-1e20);outs=ins.copy()
 for s in range(lo,hi+1):
  t=s-1
  if t==0:outs[s]=-l;continue
  w=P[i,t]
  zi=w if r<=t else P[i,t-1]+v
  zo=w if r>t else P[i,t+1]-v
  ins[s]=fscore(zi/t,(total[i]-zi)/(n-s))-l/s
  outs[s]=fscore(zo/t,(total[i]-zo)/(n-s))-l/s
 return ins,outs
@njit
def proposals(P,tot,ranks,D,edges,lo,hi,lim,k,l,u):
 z=np.zeros(len(edges))
 for h in range(len(edges)):
  i,j=edges[h]
  ai,bi=choices(P,tot,ranks,D,i,j,lo,hi,l)
  aj,bj=choices(P,tot,ranks,D,j,i,lo,hi,l)
  same=-1e20;different=-1e20
  for s in range(lo,hi+1):
   same=max(same,ai[s]+aj[s])
  if k==2:
   for s in range(lo,hi+1):
    t=lim-s
    if lo<=t<=hi:different=max(different,bi[s]+bj[t])
  else:
   c=bj.copy()
   for a in range(1,len(c)):c[a]=max(c[a],c[a-1])
   for s in range(lo,hi+1):
    t=min(hi,lim-s)
    if t>=lo:different=max(different,bi[s]+c[t])
  z[h]=max(0.,u[i]+u[j]-max(same,different))
 return z
def exact_pair(D,selected,q,k,lam):
 n=len(D);N=n-1;hi_s=n-(k-1)*q if k else n-q;lim=n-(k-2)*q if k else n
 # exact distance intervals and row sorted prefixes, plus ranks for selected opposite constraints.
 lo=np.empty((n,n),dtype=np.int64);hi=lo.copy()
 for i in range(n):
  for j in range(i,n):
   a,b=float(D[i,j]).as_integer_ratio();a*=1<<24;lo[i,j]=lo[j,i]=a//b;hi[i,j]=hi[j,i]=cd(a,b)
 def up(a,b):return cd((b-a)*Q,max(a,b)) if max(a,b) else 0
 def shift(s):return cd(-lam.numerator*Q,lam.denominator*s)
 def row_info(i):
  ids=[j for j in range(n) if j!=i]
  li=sorted(ids,key=lambda j:(int(lo[i,j]),j));hj=sorted(ids,key=lambda j:(-int(hi[i,j]),j))
  p=[0];h=[0]
  for x in li:p.append(p[-1]+int(lo[i,x]))
  for x in hj:h.append(h[-1]+int(hi[i,x]))
  return p,h,{j:t for t,j in enumerate(li,1)},{j:t for t,j in enumerate(hj,1)}
 def ubase(p,h):
  return max((0 if s==1 else up(p[s-1]*(n-s),h[n-s]*(s-1)))+shift(s) for s in range(q,hi_s+1))
 def row_choices(i,j,p,h,rl,rh):
  a=[-10**40]*(hi_s+1);b=a.copy()
  for s in range(q,hi_s+1):
   t=s-1;v=n-s
   if t==0:b[s]=shift(s);continue
   il=int(lo[i,j]);ih=int(hi[i,j])
   wi=p[t] if rl[j]<=t else p[t-1]+il
   wo=p[t] if rl[j]>t else p[t+1]-il
   # outside hi top v, respectively exclude or include j.
   ei=h[v] if rh[j]>v else h[v+1]-ih
   eo=h[v] if rh[j]<=v else h[v-1]+ih
   # r= n-1, t≥1, v<=n-2, so v+1 legal
   a[s]=up(wi*v,ei*t)+shift(s);b[s]=up(wo*v,eo*t)+shift(s)
  return a,b
 U=[];records=[];loss=0
 # keep only data for chosen partners, selected matches disjoint.
 partner={i:j for a,b in selected for i,j in [(a,b),(b,a)]};tmp={}
 for i in range(n):
  p,h,rl,rh=row_info(i);U.append(ubase(p,h))
  if i in partner:tmp[i]=row_choices(i,partner[i],p,h,rl,rh)
 for i,j in selected:
  ai,bi=tmp[i];aj,bj=tmp[j]
  same=max(ai[s]+aj[s] for s in range(q,hi_s+1))
  if k==2:diff=max(bi[s]+bj[lim-s] for s in range(q,hi_s+1) if q<=lim-s<=hi_s)
  else:
   pref=[];c=-10**40
   for x in bj:c=max(c,x);pref.append(c)
   diff=max(bi[s]+pref[min(hi_s,lim-s)] for s in range(q,hi_s+1) if lim-s>=q)
  v=max(same,diff);g=max(0,U[i]+U[j]-v);loss+=g
  records.append(dict(i=i,j=j,ui=U[i],uj=U[j],same=same,different=diff,penalty=g))
 const=cd(lam.numerator*Q*k,lam.denominator) if k else 0
 return dict(upper=sum(U)+const-loss,base=sum(U)+const,loss=loss,den=n*Q,pairs=records)
def run(D,q=1,k=0):
 n=len(D);st=time.perf_counter();hi=n-(k-1)*q if k else n-q;lim=n-(k-2)*q if k else n
 order=np.argsort(D,axis=1,kind='stable') # remove self explicitly, including zero duplicates
 ranks=np.empty_like(order);P=np.zeros((n,n))
 for i in range(n):
  ids=order[i][order[i]!=i];ranks[i,ids]=np.arange(1,n);P[i,1:]=np.cumsum(D[i,ids])
 tot=P[:,-1];S=np.zeros((n,hi-q+1))
 for a,s in enumerate(range(q,hi+1)):
  if s>1:
   aa=P[:,s-1]/(s-1);bb=(tot-P[:,s-1])/(n-s);S[:,a]=np.divide(bb-aa,np.maximum(aa,bb),out=np.zeros(n),where=np.maximum(aa,bb)>0)
 sizes=np.arange(q,hi+1)
 def f(l):return (S-l/sizes).max(1).mean()+l*k/n
 l=float(minimize_scalar(f,bounds=(-n*n,n*n),method='bounded').x) if k else 0.
 U=(S-l/sizes).max(1)
 # every pair for n <= 400; else deterministic nearest-neighbor plus most asymmetric preference boundary pairs
 E=set()
 if n<=400:E={(i,j) for i in range(n) for j in range(i+1,n)}
 else:
  for i in range(n):
   ids=order[i][order[i]!=i][:24]
   E.update((min(i,int(j)),max(i,int(j))) for j in ids)
 E=np.array(sorted(E),dtype=np.int64)
 z=proposals(P,tot,ranks,D,E,q,hi,lim,k,l,U)
 selected=[];used=set()
 for x in np.argsort(-z,kind='stable'):
  if z[x]<=1e-12:break
  i,j=map(int,E[x])
  if i not in used and j not in used:selected.append((i,j));used.update((i,j))
 out=exact_pair(D,selected,q,k,F(round(l*(1<<20)),1<<20))
 out.update(n=n,k=k,q=q,lambda_=str(F(round(l*(1<<20)),1<<20)),D_sha=hashlib.sha256(D.tobytes()).hexdigest(),upper_value=out['upper']/out['den'],base_value=out['base']/out['den'],edge_count=len(E),selected=len(selected),secs=time.perf_counter()-st)
 return out
if __name__=='__main__':
 name=sys.argv[1];X,metric=load(name);D=squareform(pdist(X,metric=metric));k,q,*_=ref[name]
 for k0,q0 in ((0,1),(k,q)):
  r=run(D,q0,k0);json.dump(r,open('size_pair_'+name+'_'+str(k0)+'.json','w'),indent=2);print(name,{x:y for x,y in r.items() if x!='pairs'},flush=True)
