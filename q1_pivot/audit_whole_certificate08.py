"""Independent all-partition ASW oracle with exact rational arithmetic.
The oracle shares no row, pair, packing, or floating silhouette formulas with the certifier.
Frozen synthetic suite: metric integer, symmetric arbitrary, discrete ties, zero rows,
all-zero, dyadic near-zero and distinct mixed scales. All feasible q for n=4..8.
"""
from fractions import Fraction as F
from itertools import combinations
import json, numpy as np
from verify_runtime08 import certificate

def partitions(xs):
    if not xs:yield ();return
    i,*tail=xs
    for r in range(len(tail)+1):
        for chosen in combinations(tail,r):
            cc=(i,)+chosen
            for p in partitions(tuple(x for x in tail if x not in chosen)):yield (cc,)+p

def oracle(D):
    d=[[F.from_float(float(v)) for v in row] for row in D];n=len(d)
    best={q:F(-2) for q in range(1,n//2+1)};cnt={q:0 for q in best}
    for p in partitions(tuple(range(n))):
        if len(p)<2:continue
        qmin=min(map(len,p));s=F(0)
        for C in p:
            if len(C)==1:continue
            for i in C:
                a=sum(d[i][j] for j in C)/(len(C)-1)
                b=min(sum(d[i][j] for j in A)/len(A) for A in p if A!=C)
                if max(a,b):s+=(b-a)/max(a,b)
        score=s/n
        for q in range(1,qmin+1):
            best[q]=max(best[q],score);cnt[q]+=1
    return best,cnt

def main():
    rng=np.random.default_rng(20261225);results=[]
    for n in range(4,9):
        for j in range(14):
            mode=j%7
            if mode==0:
                X=rng.integers(-5,6,(n,3));D=np.abs(X[:,None,:]-X[None,:,:]).sum(2).astype(float)
            else:
                A=rng.integers(0,20,(n,n));D=np.triu(A,1).astype(float);D+=D.T
                if mode==2:D=(D%3).astype(float)
                if mode==3:D[0]=D[:,0]=0
                if mode==4:D[:]=0
                if mode==5:D*=2.**-35
                if mode==6:
                    T=np.triu(rng.integers(0,2,(n,n)),1);T+=T.T
                    D[T==1]*=2.**-25
            best,cnt=oracle(D)
            for q,o in best.items():
                c=certificate(D,q);u=F(c['upper_num'],c['den']);b=F(c['reference_upper_num'],c['den'])
                assert o<=u<=b,(n,j,q,str(o),str(u),str(b),D.tolist())
                results.append(dict(n=n,case=j,mode=mode,q=q,partitions=cnt[q],exact_optimum=str(o),certificate_num=c['upper_num'],reference_num=c['reference_upper_num'],den=c['den'],valid=True,strict_reference=u<b,exact_attainment=o==u))
    out=dict(cases=70,configurations=len(results),partition_evaluations=sum(r['partitions'] for r in results),strict_reductions=sum(r['strict_reference'] for r in results),exact_attainment=sum(r['exact_attainment'] for r in results),violations=0,results=results)
    json.dump(out,open('whole_certificate_audit08.json','w'),indent=2)
    print({k:v for k,v in out.items() if k!='results'},flush=True)
if __name__=='__main__':main()
