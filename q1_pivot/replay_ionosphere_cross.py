import numpy as np,json
from fractions import Fraction as F
from scipy.spatial.distance import pdist,squareform
from independent_phase03 import load
from replay_all import prepare,ceildiv,Q,Ugrid
D=squareform(pdist(load('ionosphere')));n=len(D);N=n-1
U,C,P,TH,lo,hi=prepare(D)
TL=[sum(x) for x in lo];SU=[0]*n
for i in range(n):
 for j in range(n):
  if i!=j:SU[j]+=Ugrid(TL[i]-lo[i][j],hi[i][j]*(n-2))
r=json.load(open('independent_ionosphere_cross_cert.json'));vals=[]
for row in r['rows']:
 m=row['m'];a=[u[m-1] for u in U];b=[u[n-m-1] for u in U];cap=sum(b)+sum(sorted([x-y for x,y in zip(a,b)],reverse=True)[:m])
 if m==1:v=max(SU)
 else:
  beta=F(row['beta']);A=n-m-1;c=1+F(m,A)-F(2*N,A)*beta;h=F(N*N,A*m)*beta*beta;cQ=c*Q
  csum=ceildiv(cQ.numerator*sum(t>0 for t in TH),cQ.denominator);adj=cQ.numerator//cQ.denominator
  z=[a[i]-(adj if TH[i] else 0)+ceildiv(h.numerator*(C[i]-P[i][m-1]),h.denominator) for i in range(n)]
  v=min(cap,csum+sum(sorted(z,reverse=True)[:m]))
 assert v<=row['cert'];vals.append((m,v))
 out=[]
for q in (1,43):
 ub=max(v for m,v in vals if m>=q);saved=max(x['cert'] for x in r['rows'] if x['m']>=q);assert ub<=saved
 out.append(dict(q=q,upper=ub,saved=saved,same=ub==saved,den=n*Q,value=ub/(n*Q)))
print(out);json.dump(out,open('ionosphere_cross_replay.json','w'),indent=2)
