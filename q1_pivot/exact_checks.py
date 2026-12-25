from fractions import Fraction as F
from itertools import combinations
from collections import Counter
import numpy as np,json
def phi(a,b):return (b-a)/max(a,b) if max(a,b)>0 else F(0)
def partitions(n):
    def rec(p,k):
        if len(p)==n:
            yield tuple(p);return
        for c in range(k+1):yield from rec(p+[c],max(k,c+1))
    yield from rec([0],1)
def exact_s(D,p):
    n=len(p);out=[]
    for i in range(n):
        own=[D[i][j] for j in range(n) if i!=j and p[j]==p[i]]
        if not own:out.append(F(0));continue
        a=F(sum(own),len(own))
        bs=[]
        for c in set(p)-{p[i]}:
            vv=[D[i][j] for j in range(n) if p[j]==c];bs.append(F(sum(vv),len(vv)))
        out.append(phi(a,min(bs)))
    return out
def rows(D,i,force=None,ms=None):
    n=len(D); other=sorted((D[i][j],j) for j in range(n) if j!=i);T=sum(z for z,j in other);U={}
    for m in range(1,n):
        if ms is not None and m not in ms:continue
        t=m-1
        if t==0:
            if force is None or not force[1]:U[m]=F(0)
            continue
        take=other[:t]
        if force is not None:
            j,inside=force
            if inside and j not in [q for _,q in take]:take=take[:-1]+[(D[i][j],j)]
            if not inside and j in [q for _,q in take]:take=[z for z in take if z[1]!=j]+[other[t]]
        W=sum(z for z,j in take)
        U[m]=phi(F(W,t),F(T-W,n-1-t))
    return U
def run():
    rng=np.random.default_rng(4259); counts=Counter(); bad=[]
    for rep in range(100):
        n=int(rng.integers(4,9));X=rng.integers(-3,4,(n,int(rng.integers(1,5))))
        D=np.abs(X[:,None,:]-X[None,:,:]).sum(-1).tolist()
        U=[rows(D,i) for i in range(n)];u=[max(r.values()) for r in U]
        pairs={}
        for i,j in combinations(range(n),2):
            v=[]
            for z in [False,True]:
                v.append(max(rows(D,i,(j,z)).values())+max(rows(D,j,(i,z)).values()))
            pairs[i,j]=max(v)
        dual={(k,lam):sum(max(v-lam/m for m,v in row.items() if m<=n-k+1) for row in U)+lam*k for k in range(2,n+1) for lam in [F(-7,3),F(0),F(5,2)]}
        for p in partitions(n):
            k=len(set(p))
            if k==1:continue
            s=exact_s(D,p);counts['partitions']+=1
            sz=Counter(p);sizes=[sz[c] for c in p]
            if sum(F(1,m) for m in sizes)!=k:bad.append(('sizeidentity',rep,p))
            for i in range(n):
                counts['pointwise']+=1
                if s[i]>U[i][sizes[i]]:bad.append(('point',rep,p,i))
            for (i,j),v in pairs.items():
                counts['pair']+=1
                if s[i]+s[j]>v:bad.append(('pair',rep,p,i,j))
            for lam in [F(-7,3),F(0),F(5,2)]:
                counts['cardinality']+=1
                if sum(s)>dual[k,lam]:bad.append(('dual',rep,p,str(lam)))
            # Occupancy objective exact for two groups: all m assignments via sorted deltas.
            if k==2:
                m=min(sz.values()); b=[r[n-m] for r in U];a=[r[m] for r in U]
                v=sum(b)+sum(sorted([x-y for x,y in zip(a,b)],reverse=True)[:m])
                counts['capacity_2']+=1
                if sum(s)>v:bad.append(('capacity',rep,p))
    print(dict(counts),len(bad));json.dump(dict(counts=dict(counts),bad=bad),open('exact_checks.json','w'),indent=2)
    assert not bad
if __name__=='__main__':run()
