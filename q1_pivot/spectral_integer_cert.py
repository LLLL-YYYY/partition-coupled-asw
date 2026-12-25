"""Exact dyadic proof of a spectral lower eigenvalue bound, and rational shared-cut certificate.
No reliance on floating eigensolver correctness: integer matrix products & residual norms.
"""
import numpy as np,json,time,sys,hashlib
from scipy.linalg import eigh
from scipy.spatial.distance import pdist,squareform
from fractions import Fraction as F
from original_protocol import load,ref
Q=1<<30;Y=1<<24;Z=Y*Y
def cd(a,b):return -((-a)//b)
def cf(x):return cd(x.numerator,x.denominator)
def norm_row(M):return max(sum(abs(int(v)) for v in r) for r in M)
def enclose_R(D):
 n=len(D);lo=np.empty((n,n),dtype=np.int64);hi=lo.copy()
 for i in range(n):
  for j in range(i,n):
   a,b=float(D[i,j]).as_integer_ratio();a*=1<<24
   lo[i,j]=lo[j,i]=a//b;hi[i,j]=hi[j,i]=cd(a,b)
 TL=lo.sum(axis=1).tolist();TH=hi.sum(axis=1).tolist()
 RL=np.empty((n,n),dtype=np.int64);RH=RL.copy()
 for i in range(n):
  for j in range(n):
   RL[i,j]=int(lo[i,j])*Q//TH[i] if TH[i] else 0
   RH[i,j]=min(Q,cd(int(hi[i,j])*Q,TL[i])) if TL[i] else (Q if TH[i] else 0)
 np.fill_diagonal(RL,0);np.fill_diagonal(RH,0)
 return RL,RH,np.array([int(x>0) for x in TH])
def spectral_lower(D, certificate_file=None, replay=False):
 n=len(D);RL,RH,nz=enclose_R(D);M=int(nz.sum())
 CL=RL.sum(axis=0);CH=RH.sum(axis=0)
 # exact interval for centered symmetric normalized matrix in common units.
 al=RL+RL.T;ah=RH+RH.T;sl=al.sum(axis=1);sh=ah.sum(axis=1)
 tl=int(sl.sum());th=int(sh.sum());den=2*n*n*Q
 low=n*n*al-n*(sh[:,None]+sh[None,:])+tl
 high=n*n*ah-n*(sl[:,None]+sl[None,:])+th
 # eigen proposal for arbitrary midpoint; not evidence
 mid=(low.astype(float)+high.astype(float))/(2*den)
 if replay:
  cert=np.load(certificate_file);li=cert['li'];Vi=cert['Vi'];lam=li.astype(float)/Q
  assert li.shape==(n,) and Vi.shape==(n,n)
 else:
  lam,V=eigh(mid,check_finite=False)
  li=np.rint(lam*Q).astype(np.int64);Vi=np.rint(V*Y).astype(np.int64)
  if certificate_file:np.savez_compressed(certificate_file,li=li,Vi=Vi)
 assert n*int(abs(Vi).max())**2 < (1<<62)
 assert int(abs(Vi).max())*int(abs(li).max()) < (1<<61)
 product=Vi*li[None,:]
 Bi=(product+Q//2)//Q
 E=Bi*Q-product
 assert n*int(abs(Bi).max())*int(abs(Vi).max()) < (1<<62)
 BQ=Bi@Vi.T
 G=Vi@Vi.T-np.eye(n,dtype=np.int64)*Z
 alpha=F(norm_row(G),Z)
 # entrywise discrepancy for normalized centered matrix and BQ on common integer scale.
 rad=0
 for i in range(n):
  row=0
  for j in range(n):
   a=int(low[i,j])*Z//den-int(BQ[i,j]);b=cd(int(high[i,j])*Z,den)-int(BQ[i,j])
   row+=max(abs(a),abs(b))
  rad=max(rad,row)
 rho=F(rad,Z)
 col=np.abs(Vi).sum(axis=0).tolist()
 e=max(sum(abs(int(x))*int(y) for x,y in zip(v,col)) for v in E)
 eta=F(e,Y*Q*Y)
 eig=F(int(li.min()),Q)
 ell=eig*(1+alpha if eig<=0 else max(F(0),1-alpha))-rho-eta
 return ell,CL.tolist(),CH.tolist(),nz.tolist(),dict(ell=str(ell),ell_value=float(ell),eig_proposal=float(lam.min()),alpha=float(alpha),rho=float(rho),eta=float(eta),scale_Q=Q,scale_Y=Y)
def main(name):
 k,q,*_=ref[name];assert k==2
 X,metric=load(name);D=squareform(pdist(X,metric=metric));n=len(D);N=n-1
 prev=json.load(open('spectral_cross_'+name+'.json'))
 assert prev['q']==q
 ell,CL,CH,nz,meta=spectral_lower(D);M=sum(nz)
 results=[]
 for row in prev['rows']:
  m=row['m'];L=n-m;mu=F(m,n)
  b1=min(F(1)-F(m,2*N),max(F(0),F(round(row['beta1']*(1<<20)),1<<20)))
  b2=min(F(1)-F(L,2*N),max(F(0),F(round(row['beta2']*(1<<20)),1<<20)))
  cL=1+F(m,L-1)-F(2*N,L-1)*b1;hL=F(N*N,(L-1)*m)*b1*b1
  cS=1+F(L,m-1)-F(2*N,m-1)*b2;hS=F(N*N,(m-1)*L)*b2*b2
  const=cL*M+(hL+hS)*(mu*mu*M-ell*m*(1-mu))
  zcoef=cS-cL+hS-mu*(hL+hS);ccoef=hL-mu*(hL+hS)
  vals=[cf(Q*zcoef*int(nz[i])+ccoef*(CH[i] if ccoef>=0 else CL[i])) for i in range(n)]
  num=cf(const*Q)+sum(sorted(vals,reverse=True)[:m])
  results.append(dict(m=m,upper=num,beta1=str(b1),beta2=str(b2)))
 ub=max(x['upper'] for x in results);den=n*Q
 r=dict(name=name,n=n,q=q,den=den,ub=ub,ub_value=ub/den,meta=meta,rows=results,D_sha=hashlib.sha256(D.tobytes()).hexdigest())
 json.dump(r,open('spectral_cert_'+name+'.json','w'),indent=2);print(name,ub/den,meta,flush=True)
if __name__=='__main__':main(sys.argv[1])
