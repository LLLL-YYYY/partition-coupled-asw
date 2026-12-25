import numpy as np
from fractions import Fraction as R
from itertools import combinations
from pair_analytic06 import *
rng=np.random.default_rng(72603)
checks=0;cases=0
for n in range(4,9):
 for trial in range(5):
    # Symmetric but generally nonmetric, with duplicates/zeros; use independently computed row-difference envelope.
    D=rng.integers(0,15,(n,n));D=np.triu(D,1);D=(D+D.T).astype(np.float32)
    ls,rs=bands(n);p=make_profile(D,ls,rs,0,min(3,n-1));rs[-1]=n-2
    u=np.full(n,Q,np.int64);edges=np.array(list(combinations(range(n),2)),np.int64)
    dd=np.array([int(D[i,j])*2**24 for i,j in edges],np.int64)
    upper=np.array([int(np.max(np.abs(D[i]-D[j])))*2**24 for i,j in edges],np.int64)
    out=coupled(n,ls,rs,p['P'],p['V'],p['F'],u,p['a'],edges,dd,upper,0)
    def partitions(rem):
        if not rem:yield [];return
        a,*b=rem
        for m in range(len(rem)):
            for ss in combinations(b,m):
                for tail in partitions([x for x in b if x not in ss]):yield [[a,*ss],*tail]
    for block in partitions(list(range(n))):
        if len(block)<2:continue
        cl={x:z for z,g in enumerate(block) for x in g};v=[]
        for i in range(n):
            g=block[cl[i]]
            if len(g)==1:v.append(R(0));continue
            a=R(sum(int(D[i,j]) for j in g),len(g)-1)
            b=min(R(sum(int(D[i,j]) for j in h),len(h)) for z,h in enumerate(block) if z!=cl[i])
            v.append((b-a)/max(a,b) if max(a,b) else R(0))
        for e,(i,j) in enumerate(edges):
            assert (v[i]+v[j])*Q<=int(out[e,0 if cl[i]==cl[j] else 1]);checks+=1
        cases+=1
print('PASS arbitrary symmetric q1',cases,'partitions',checks,'edge-case inequalities')
