"""Direct largest-cluster envelope for unrestricted count, no k scan.

For size L=n-m, outside group sizes in [q,min(m,L)], so take
zero price: no harmonic count correction and no count assumption.
"""
import numpy as np, json,time,hashlib,sys
from fractions import Fraction as F
from scipy.spatial.distance import pdist,squareform
from original_protocol import load,ref
from largest_cert import prepare
from cross_mass_cert import Q,ceilfrac,top_int,ratio_grid

def cert(D,q):
 n=len(D);N=n-1;start=time.perf_counter();U,C,P,nz=prepare(D)
 pref=np.maximum.accumulate(U[:,q-1:],axis=1)
 nz=nz.astype(np.int64);M=int(nz.sum())
 lo=np.floor(np.ldexp(D,24)).astype(np.int64);hi=np.ceil(np.ldexp(D,24)).astype(np.int64)
 if q==1 and n>=3:
  aa=lo.sum(axis=1)[:,None]-lo;bb=hi*(n-2)
  sing=ratio_grid(bb-aa,np.maximum(aa,bb),True);np.fill_diagonal(sing,0)
  singmax=int(sing.sum(axis=0,dtype=np.int64).max())
 else:singmax=None
 rows=[]
 # L may be 1 only if q=1; all singleton. All other m are q..n-max(q,2).
 for m in range(q,n-q+1):
  L=n-m
  if L==1:
   rows.append(dict(m=m,ub=0,case='all-singletons'));continue
  if m==1:
   rows.append(dict(m=m,ub=singmax,case='isolated'));continue
  A=L-1;cap=min(m,L)
  a=pref[:,cap-q]; b=U[:,L-1]; capv=int(b.sum())+top_int(a-b,m)
  v=C-P[:,m-1]
  lim=1-m/(2*N)
  # Float selection only; validate one exact rational beta.
  best=float('inf');bestbeta=0.
  for beta in [lim*x for x in (1,.85,.7,.55,.4,.25,0.)]:
   c=1+m/A-2*N*beta/A;h=N*N*beta*beta/(A*m)
   val=c*Q*M+np.partition(a-nz*c*Q+h*v,n-m)[-m:].sum()
   if val<best:best=val;bestbeta=beta
  beta=min(F(round(bestbeta*(1<<20)),1<<20),1-F(m,2*N))
  c=1+F(m,A)-F(2*N,A)*beta;h=F(N*N,A*m)*beta*beta;cQ=c*Q
  sub=cQ.numerator//cQ.denominator;csum=ceilfrac(cQ*M)
  assert n*(Q+abs(sub)+ceilfrac(h*max(abs(int(v.min())),abs(int(v.max()))))) < (1<<60)
  penalty=np.fromiter((-((-int(x)*h.numerator)//h.denominator) for x in v),dtype=np.int64,count=n)
  cv=csum+top_int(a-nz*sub+penalty,m)
  rows.append(dict(m=m,cap=capv,cross=cv,beta=str(beta),ub=min(capv,cv)))
 ub=max(r['ub'] for r in rows);den=n*Q
 return dict(q=q,n=n,den=den,ub=ub,ub_value=ub/den,secs=time.perf_counter()-start,max_m=max(rows,key=lambda r:r['ub'])['m'],rows=rows)
if __name__=='__main__':
 name=sys.argv[1];X,metric=load(name);D=squareform(pdist(X,metric=metric));base=json.load(open('original_'+name+'.json'));h=hashlib.sha256(D.tobytes()).hexdigest();assert h==base['D_sha']
 for q in (1,ref[name][1]):
  a=cert(D,q);a['D_sha']=h
  json.dump(a,open(f'unknown_largest_{name}_{q}.json','w'),indent=2)
  print(name,q,a['ub_value'],a['max_m'],a['secs'],base['author_ub' if q==1 else 'author_ubm'],flush=True)
