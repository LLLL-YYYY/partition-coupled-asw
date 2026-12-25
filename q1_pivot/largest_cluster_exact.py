from fractions import Fraction as F
from exact_checks import rows,exact_s,partitions
from collections import Counter
import numpy as np,json
def run():
    rng=np.random.default_rng(64721);tests=Counter();bad=[]
    for rep in range(80):
        n=int(rng.integers(4,9));N=n-1
        if rep%4==0:
            D=rng.integers(0,12,(n,n));D=np.triu(D,1);D=D+D.T
            if rep%8==0:D[0,:]=D[:,0]=0
            D=D.tolist()
        else:
            X=rng.integers(-2,3,(n,int(rng.integers(1,4))));D=np.abs(X[:,None,:]-X[None,:,:]).sum(-1).tolist()
        T=[sum(d) for d in D];r=[F(1,t) if t else F(0) for t in T]
        C=[sum(r[i]*D[i][j] for i in range(n)) for j in range(n)]
        U=[rows(D,i) for i in range(n)]
        bounds={}
        for k in range(2,n):
            for q in [1,2]:
                for m in range((k-1)*q,n-(n+k-1)//k+1):
                    L=n-m;A=L-1;cap=min(L,m-(k-2)*q)
                    if cap<q or L<q or L==1:continue
                    pr=[r[i]*sum(sorted(D[i][j] for j in range(n) if i!=j)[:m-1]) for i in range(n)]
                    for l in [F(-1,2),F(0),F(3,2)]:
                        a=[max(U[i][s]-l/s for s in range(q,cap+1)) for i in range(n)]
                        b=[U[i][L] for i in range(n)]
                        cb=sum(b)+sum(sorted([a[i]-b[i] for i in range(n)],reverse=True)[:m])+l*(k-1)
                        for fac in [F(1,2),F(1)]:
                            beta=(1-F(m,2*N))*fac;c=1+F(m,A)-F(2*N,A)*beta;h=F(N*N,A*m)*beta*beta
                            cv=[c if T[i] else F(0) for i in range(n)]
                            ub=sum(cv)+sum(sorted([a[i]-cv[i]+h*(C[i]-pr[i]) for i in range(n)],reverse=True)[:m])+l*(k-1)
                            bounds.setdefault((k,m,q),[]).append((cb,ub))
        for p in partitions(n):
            cnt=Counter(p);k=len(cnt)
            if k in [1,n]:continue
            m=n-max(cnt.values());s=sum(exact_s(D,p))
            for q in [1,2]:
                if min(cnt.values())<q:continue
                for cb,ub in bounds[k,m,q]:
                    tests['capacity']+=1;tests['cross']+=1
                    if s>cb or s>ub:bad.append([rep,p,q,str(s),str(cb),str(ub)])
            tests['partitions']+=1
    print(dict(tests=tests,bad=len(bad)),flush=True)
    json.dump(dict(tests=dict(tests),bad=bad),open('largest_cluster_exact.json','w'),indent=2)
    assert not bad
if __name__=='__main__':run()
