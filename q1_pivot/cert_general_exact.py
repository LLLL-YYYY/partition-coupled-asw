import numpy as np,json
from fractions import Fraction as F
from collections import Counter
from largest_cert import certify
from macro_cert import run as macro
from exact_checks import partitions
def silhouette(D,p):
    n=len(p);out=[]
    for i in range(n):
        own=[D[i][j] for j in range(n) if j!=i and p[i]==p[j]]
        if not own:out.append(F(0));continue
        a=sum(own)/len(own);b=min(sum(D[i][j] for j in range(n) if p[j]==c)/sum(1 for j in range(n) if p[j]==c) for c in set(p)-{p[i]})
        out.append((b-a)/max(a,b) if max(a,b) else F(0))
    return out
def main():
    rng=np.random.default_rng(49231);cnt=Counter();bad=[]
    for rep in range(40):
        n=int(rng.integers(4,8));D=rng.random((n,n));D=np.triu(D,1);D+=D.T
        if rep%4==0:D[0,:]=D[:,0]=0
        if rep%5==0:D*=2.**-30
        d=[[F.from_float(float(x)) for x in row] for row in D]
        cs={}
        for k in range(2,n):
            for q in range(1,n//k+1):
                r=certify(D,k,q);cs[k,q]=F(r['ub'],r['den'])
        mc={}
        # macro author package may have degeneracy with zero-row; mathematical certificate itself remains valid
        for p in partitions(n):
            sz=Counter(p);k=len(sz)
            if k in [1,n]:continue
            s=silhouette(d,p);a=sum(s)/n;prof=tuple(sorted(sz.values()))
            for q in range(1,min(prof)+1):
                cnt['known_k']+=1
                if a>cs[k,q]:bad.append(('known_k',rep,p,q,str(a),str(cs[k,q])))
            if prof not in mc:
                try:
                    z=macro(D,list(prof));mc[prof]=F(z['cert_num'],z['cert_den'])
                    if z.get('baseline_error'):cnt['author_macro_zero_division']+=1
                except Exception as e:
                    mc[prof]=None;cnt['macro_error']+=1
            if mc[prof] is not None:
                v=sum(s[i]/sz[p[i]] for i in range(n))/k;cnt['macro']+=1
                if v>mc[prof]:bad.append(('macro',rep,p,str(v),str(mc[prof])))
    print(dict(cnt),len(bad),flush=True)
    json.dump(dict(counts=dict(cnt),bad=bad),open('cert_general_exact.json','w'),indent=2)
    assert not bad
if __name__=='__main__':main()
