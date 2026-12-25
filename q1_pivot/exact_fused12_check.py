"""Independent exact quotient mode audit for the fused row kernel."""
import json, numpy as np
from fractions import Fraction as F
from pathlib import Path
from fused_pair12 import certificate,Q
from audit_whole_certificate08 import oracle
def main():
 r=[];rng=np.random.default_rng(20261225)
 for n in range(4,9):
  for j in range(14):
   mode=j%7
   if mode==0:X=rng.integers(-5,6,(n,3));D=np.abs(X[:,None,:]-X[None,:,:]).sum(2).astype(float)
   else:
    A=rng.integers(0,20,(n,n));D=np.triu(A,1).astype(float);D+=D.T
    if mode==2:D=(D%3).astype(float)
    if mode==3:D[0]=D[:,0]=0
    if mode==4:D[:]=0
    if mode==5:D*=2.**-35
    if mode==6:
     T=np.triu(rng.integers(0,2,(n,n)),1);T+=T.T;D[T==1]*=2.**-25
   best,cnt=oracle(D)
   for q,o in best.items():
    res,info=certificate(D,q,detail=True,exact=True);ls,rs,p,E,dl,dh,out,w,G=info
    for i in range(n):
     f=sorted(F.from_float(float(D[i,k]))*2**24 for k in range(n) if i!=k)
     lo=[a.numerator//a.denominator for a in f];hi=[-(-a.numerator//a.denominator) for a in f]
     up=[F(0)] if q==1 else [];dn=up.copy()
     for t in range(max(1,q-1),n-q):
      def score(a,b):return F(b-a,max(a,b)) if max(a,b) else F(0)
      up.append(score(sum(lo[:t])*(n-1-t),(sum(hi[t:]))*t))
      dn.append(score(sum(hi[:t])*(n-1-t),(sum(lo[t:]))*t))
     u=max(up)*Q;l=max(dn)*Q
     assert int(p['u'][i])==-(-u.numerator//u.denominator) and int(p['l'][i])==l.numerator//l.denominator
    assert o<=F(res['upper_num'],res['den'])<=F(res['reference_upper_num'],res['den'])
    r.append(dict(n=n,case=j,mode=mode,q=q,partitions=cnt[q],row_comparisons=n,upper_num=res['upper_num'],den=res['den'],exact_optimum=str(o)))
 o=dict(configs=len(r),partitions=sum(x['partitions'] for x in r),rows=sum(x['row_comparisons'] for x in r),violations=0,records=r)
 Path('fused12_exact_stress.json').write_text(json.dumps(o,indent=2));print({k:v for k,v in o.items() if k!='records'},flush=True)
if __name__=='__main__':main()
