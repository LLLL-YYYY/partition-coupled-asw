"""Independent exact integer replay of frozen panel; no production arithmetic."""
import numpy as np,json,time,sys,hashlib
from scipy.spatial.distance import squareform,pdist
from independent_phase03 import load
from replay_all import prepare,ceildiv,Q,F
def one(D,U,C,P,TH,r):
 n=len(D);N=n-1;k=r['k'];q=r['min_size'];lams=set(F(z[key]) for z in r['rows'] if z.get('m')!=n-1 for key in ['lambda_cap','lambda_cross'])
 stores={};ua=np.asarray(U,dtype=np.int64)
 for l in lams:
  a=np.asarray([ceildiv(-l.numerator*Q,l.denominator*s) for s in range(q,n)],dtype=np.int64)
  stores[l]=np.maximum.accumulate(ua[:,q-1:]+a,axis=1)
 check=[];ms=[]
 for row in r['rows']:
  m=row['m'];L=n-m;A=L-1;cap=min(L,m-(k-2)*q);ms.append(m)
  if L==1:check.append(0);continue
  lc=F(row['lambda_cap']);lx=F(row['lambda_cross'])
  b=ua[:,L-1].tolist();av=stores[lc][:,cap-q].tolist()
  cb=sum(b)+sum(sorted([x-y for x,y in zip(av,b)],reverse=True)[:m])+ceildiv(lc.numerator*Q*(k-1),lc.denominator)
  beta=F(row['beta']);assert 0<=beta<=1-F(m,2*N)
  c=1+F(m,A)-F(2*N,A)*beta;h=F(N*N,A*m)*beta*beta;cQ=c*Q
  csum=ceildiv(cQ.numerator*sum(x>0 for x in TH),cQ.denominator);adj=cQ.numerator//cQ.denominator
  av=stores[lx][:,cap-q].tolist()
  z=[av[i]-(adj if TH[i] else 0)+ceildiv(h.numerator*(C[i]-P[i][m-1]),h.denominator) for i in range(n)]
  cr=csum+sum(sorted(z,reverse=True)[:m])+ceildiv(lx.numerator*Q*(k-1),lx.denominator)
  assert cb<=row['cap'] and cr<=row['cross'];check.append(min(cb,cr))
 assert ms==list(range((k-1)*q,n-(n+k-1)//k+1))
 # In the frozen panel every largest profile suffices or original dual is tied.
 if max(check)>r['ub']:raise RuntimeError(('dual-only needed',max(check),r['ub']))
 return dict(k=k,q=q,profiles=len(check),ub=max(check),saved=r['ub'],same=max(check)==r['ub'],den=n*Q)
def main(name):
 st=time.perf_counter();z=json.load(open('independent_'+name+'.json'));D=squareform(pdist(load(name)));assert hashlib.sha256(D.tobytes()).hexdigest()==z['D_sha']
 U,C,P,TH,lo,hi=prepare(D)
 results=[one(D,U,C,P,TH,x['full_cert']) for x in z['results']]
 out=dict(name=name,D_sha=z['D_sha'],results=results,secs=time.perf_counter()-st)
 json.dump(out,open('independent_replay_'+name+'.json','w'),indent=2);print(out,flush=True)
if __name__=='__main__':main(sys.argv[1])
