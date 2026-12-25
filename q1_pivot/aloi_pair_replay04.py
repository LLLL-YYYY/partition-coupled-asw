"""Independent pure-integer replay of size-pair certificate, from saved edge list.
Explicitly remove forced partner and sort remaining row, no rank-update formula.
"""
import json,time,hashlib,sys,numpy as np
from scipy.spatial.distance import pdist,squareform
from fractions import Fraction as F
from aloi_phase04 import load
import pandas as pd
Q=1<<30
def cd(a,b):return -((-a)//b)
def up(a,b):return cd((b-a)*Q,max(a,b)) if max(a,b) else 0
def prefix(v):
 out=[0]
 for x in v:out.append(out[-1]+int(x))
 return out
def replay(D,r):
 n=len(D);assert hashlib.sha256(D.tobytes()).hexdigest()==r['D_sha']
 k,q,lam=r['k'],r['q'],F(r['lambda_']);hiS=n-(k-1)*q if k else n-q;limit=n-(k-2)*q if k else n
 shift=[cd(-lam.numerator*Q,lam.denominator*s) if s else 0 for s in range(hiS+1)]
 used=set();par={}
 for a in r['pairs']:
  i,j=a['i'],a['j'];assert i not in used and j not in used and i!=j;used.update([i,j]);par[i]=j;par[j]=i
 U=[];forced={}
 for i in range(n):
  L=[];H=[]
  for x in D[i]:
   a,b=float(x).as_integer_ratio();a*=1<<24;L.append(a//b);H.append(cd(a,b))
  p=prefix(sorted(L[j] for j in range(n) if j!=i));h=prefix(sorted((H[j] for j in range(n) if j!=i),reverse=True))
  U.append(max((0 if s==1 else up(p[s-1]*(n-s),h[n-s]*(s-1)))+shift[s] for s in range(q,hiS+1)))
  if i not in par:continue
  j=par[i]
  pp=prefix(sorted(L[a] for a in range(n) if a!=i and a!=j));hh=prefix(sorted((H[a] for a in range(n) if a!=i and a!=j),reverse=True))
  u=[-10**40]*(hiS+1);v=u.copy()
  for s in range(q,hiS+1):
   t=s-1;z=n-s
   if t==0:v[s]=shift[s];continue
   u[s]=up((L[j]+pp[t-1])*z,hh[z]*t)+shift[s]
   v[s]=up(pp[t]*z,(H[j]+hh[z-1])*t)+shift[s]
  forced[i]=(u,v)
 loss=0
 for a in r['pairs']:
  i,j=a['i'],a['j'];ui,vi=forced[i];uj,vj=forced[j]
  same=max(ui[s]+uj[s] for s in range(q,hiS+1))
  if k==2:diff=max(vi[s]+vj[limit-s] for s in range(q,hiS+1) if q<=limit-s<=hiS)
  else:
   pre=[];z=-10**40
   for x in vj:z=max(x,z);pre.append(z)
   diff=max(vi[s]+pre[min(hiS,limit-s)] for s in range(q,hiS+1) if limit-s>=q)
  pen=max(0,U[i]+U[j]-max(same,diff))
  assert (same,diff,pen)==(a['same'],a['different'],a['penalty']), (name,i,j)
  loss+=pen
 c=cd(lam.numerator*Q*k,lam.denominator) if k else 0
 ub=sum(U)+c-loss;assert ub==r['upper'] and loss==r['loss']
 return dict(k=k,q=q,edges=len(r['pairs']),upper=ub,den=r['den'],value=ub/r['den'],same=True)
def main(view):
 df=load(view);df=df.groupby('class',group_keys=False).apply(lambda g:g.sample(n=100,random_state=42)).reset_index(drop=True)
 dim=125 if view=='5x5x5' else 504
 for classes,seed in [(2,872),(5,25)]:
  np.random.seed(seed);chosen=np.random.choice(df['class'].unique(),size=classes,replace=False)
  sub=df[df['class'].isin(chosen)];D=squareform(pdist(sub.iloc[:,:dim].to_numpy(),metric='cityblock'));n=len(D)
  a=json.load(open(f'aloi_{view}_{classes}.json'));assert len(a['rows'])==3
  assert hashlib.sha256(D.tobytes()).hexdigest()==a['D_sha']
  out=[]
  for key,z in a['q_bounds'].items():
   r=z['pair'];v=replay(D,r);v['final_ub']=z['final_ub'];v['reference_lower']=z['reference_lower'];v['strict']=v['final_ub']<v['reference_lower']
   assert v['strict']
   out.append(v);print(view,classes,v,flush=True)
  json.dump(out,open(f'aloi_replay_{view}_{classes}.json','w'),indent=2)
if __name__=='__main__':main(sys.argv[1])
