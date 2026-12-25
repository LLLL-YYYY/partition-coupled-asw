from fractions import Fraction as F
from itertools import combinations
import numpy as np,json
from spectral_integer_cert import spectral_lower
from exact_checks import exact_s
Q=1<<30
def check_psd(A,ell):
 # exact LDL^T positive-definite check (certificate ell is deliberately strict)
 n=len(A);L=[[F(0)]*n for _ in range(n)];d=[]
 for i in range(n):
  v=A[i][i]-ell-sum(L[i][j]**2*d[j] for j in range(i))
  if v<=0:return False
  d.append(v);L[i][i]=F(1)
  for k in range(i+1,n):L[k][i]=(A[k][i]-sum(L[k][j]*L[i][j]*d[j] for j in range(i)))/v
 return True
def cd(a,b):return -((-a)//b)
def main():
 rng=np.random.default_rng(34670);bad=[];checks=0;psd=0
 for rep in range(80):
  n=int(rng.integers(4,9));N=n-1
  D=rng.random((n,n));D=np.triu(D,1);D+=D.T
  if rep%4==0:D[:,0]=D[0,:]=0
  if rep%6==0:D*=2.**-30
  ell,CL,CH,nz,meta=spectral_lower(D)
  d=[[F.from_float(float(v)) for v in row] for row in D]
  T=[sum(row) for row in d];R=[[v/T[i] if T[i] else F(0) for v in d[i]] for i in range(n)]
  A=[[(R[i][j]+R[j][i])/2 for j in range(n)] for i in range(n)];g=list(map(sum,A));M=sum(g)
  Ac=[[A[i][j]-(g[i]+g[j])/n+M/(n*n) for j in range(n)] for i in range(n)]
  if not check_psd(Ac,ell):bad.append(('PSD',rep,str(ell)))
  psd+=1
  for m in range(2,n//2+1):
   L=n-m;mu=F(m,n)
   for a in [F(1,2),F(1)]:
    b1=(1-F(m,2*N))*a;b2=(1-F(L,2*N))*a
    cL=1+F(m,L-1)-F(2*N,L-1)*b1;hL=F(N*N,(L-1)*m)*b1*b1
    cS=1+F(L,m-1)-F(2*N,m-1)*b2;hS=F(N*N,(m-1)*L)*b2*b2
    cons=cL*M+(hL+hS)*(mu*mu*M-ell*m*(1-mu));z=cS-cL+hS-mu*(hL+hS);c=hL-mu*(hL+hS)
    v=[Q*z*nz[i]+c*(CH[i] if c>=0 else CL[i]) for i in range(n)]
    ui=cd((cons*Q).numerator,(cons*Q).denominator)+sum(sorted([cd(x.numerator,x.denominator) for x in v],reverse=True)[:m])
    ub=F(ui,n*Q)
    for B in combinations(range(n),m):
     # exact ASW from original distances, no floating.
     z=[int(i in B) for i in range(n)];own=[sum(d[i][j] for j in range(n) if i!=j and z[i]==z[j])/(sum(x==z[i] for x in z)-1) for i in range(n)]
     ext=[sum(d[i][j] for j in range(n) if z[i]!=z[j])/sum(x!=z[i] for x in z) for i in range(n)]
     sc=sum((b-a)/max(a,b) if max(a,b) else F(0) for a,b in zip(own,ext))/n
     checks+=1
     if sc>ub:bad.append(('UB',rep,B,str(sc),str(ub)))
 print(dict(psd=psd,partitions=checks,bad=len(bad)),flush=True);json.dump(dict(psd=psd,partitions=checks,bad=bad),open('spectral_exact_check.json','w'))
 assert not bad
if __name__=='__main__':main()
