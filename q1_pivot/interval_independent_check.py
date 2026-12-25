import numpy as np,json,math
from fractions import Fraction as F
from itertools import combinations
from cross_mass_cert import ratio_grid,certify,Q
from cross_mass import run
def exact_phi(a,b):
    return (b-a)/max(a,b) if max(a,b)>0 else F(0)
def eval_partition(D,S):
    n=len(D);ss=F(0);S=set(S)
    for i in range(n):
        own=S if i in S else set(range(n))-S
        if len(own)==1:continue
        a=sum(D[i][j] for j in own if j!=i)/(len(own)-1)
        b=sum(D[i][j] for j in range(n) if j not in own)/(n-len(own))
        ss+=exact_phi(a,b)
    return ss/n
def main():
    rng=np.random.default_rng(45101)
    a=rng.integers(-(1<<62),1<<62,size=100000,dtype=np.int64);b=rng.integers(1,1<<62,size=100000,dtype=np.int64);a=np.clip(a,-b,b)
    U=ratio_grid(a,b,True);L=ratio_grid(a,b,False)
    bad=[]
    for x,y,u,l in zip(a,b,U,L):
        if not int(l)*int(y)<=Q*int(x)<=int(u)*int(y):bad.append(('ratio',int(x),int(y),int(l),int(u)))
    partitions=0;cases=0
    for rep in range(100):
        n=int(rng.integers(4,9))
        # binary64 values with varied dyadic scales and nonmetric zeros
        D=rng.random((n,n));D=np.triu(D,1);D+=D.T
        if rep%4==0:D[0,:]=D[:,0]=0
        if rep%6==0:D*=2.**-30
        d=[[F.from_float(float(x)) for x in row] for row in D]
        f=run(D);c=certify(D,f['rows'])
        den=c['den']
        for m in range(1,n//2+1):
            for S in combinations(range(n),m):
                x=eval_partition(d,S);partitions+=1
                if x>F(c['rows'][m-1]['cert'],den):bad.append(('ub',rep,S,str(x),str(F(c['rows'][m-1]['cert'],den))))
                if m==1 and S[0]==c['singleton_idx'] and x<F(c['lb_single'],den):bad.append(('lb',rep,S,str(x),str(F(c['lb_single'],den))))
        cases+=1
    z=dict(ratio_checks=len(a)*2,partitions=partitions,cases=cases,bad=bad)
    print({k:len(v) if isinstance(v,list) else v for k,v in z.items()})
    json.dump(z,open('interval_independent_check.json','w'),indent=2)
    assert not bad
if __name__=='__main__':main()
