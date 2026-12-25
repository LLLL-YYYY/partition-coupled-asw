from fractions import Fraction as F
from exact_checks import rows,exact_s
from itertools import combinations
import numpy as np,json
def run():
    rng=np.random.default_rng(99231)
    tests=0;cnt=0;dups=0;bad=[]
    for rep in range(120):
        n=int(rng.integers(4,10));N=n-1
        if rep%4==0:
            # arbitrary symmetric nonmetric integer distances, some zero rows
            D=rng.integers(0,12,(n,n));D=np.triu(D,1);D=D+D.T
            if rep%8==0:D[0,:]=D[:,0]=0
            D=D.tolist()
        else:
            X=rng.integers(-2,3,(n,int(rng.integers(1,4))));D=np.abs(X[:,None,:]-X[None,:,:]).sum(-1).tolist()
        T=[sum(d) for d in D]
        if any(x==0 for x in T):dups+=1
        r=[F(1,t) if t else F(0) for t in T]
        C=[sum(r[i]*D[i][j] for i in range(n)) for j in range(n)]
        for m in range(1,n//2+1):
            A=n-m-1
            U=[rows(D,i)[m] for i in range(n)]
            prefix=[r[i]*sum(sorted(D[i][j] for j in range(n) if j!=i)[:m-1]) for i in range(n)]
            if m==1:
                bs=[]
                for j in range(n):
                    s=exact_s(D,[int(i==j) for i in range(n)])
                    bs.append(sum(s))
                opt=max(bs)
                cnt+=n
                continue
            for f in [F(0),F(1,4),F(1,2),F(3,4),F(1)]:
                beta=(1-F(m,2*N))*f
                c=1+F(m,A)-F(2*N,A)*beta
                h=F(N*N,A*m)*beta*beta
                cv=[c if T[i] else F(0) for i in range(n)]
                u=sum(cv)+sum(sorted([U[i]-cv[i]+h*(C[i]-prefix[i]) for i in range(n)],reverse=True)[:m])
                for S in combinations(range(n),m):
                    z=[int(i in S) for i in range(n)]
                    ss=sum(exact_s(D,z))
                    tests+=1
                    if ss>u:bad.append([rep,n,m,str(beta),S,str(ss),str(u)])
    print(dict(tests=tests,singletons=cnt,zero_rows=dups,bad=len(bad)),flush=True)
    json.dump(dict(tests=tests,singletons=cnt,zero_rows=dups,bad=bad),open('cross_mass_exact.json','w'),indent=2)
    assert not bad
if __name__=='__main__':run()
