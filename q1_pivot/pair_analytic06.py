import numpy as np,hashlib,ctypes,time,json,sys,math
from pathlib import Path
from exact_cityblock05 import ExactCityblock
Q=1<<30
lib=ctypes.CDLL(str(Path('pair_analytic06_lib.so').resolve()))
ptr=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
lib.coupled.argtypes=[ctypes.c_int]*3+[ptr]*10+[ctypes.c_int64,ptr]
lib.coupled.restype=ctypes.c_int
def bands(n):
    ls=[];rs=[];l=1
    while l<=n-3:
        r=min(n-3,l if l<=64 else max(l,int(l*1.12)))
        ls.append(l);rs.append(r);l=r+1
    return np.array(ls,np.int64),np.array(rs,np.int64)
def make_profile(D,ls,rs,start,K=12):
    D=D.copy()
    n=D.shape[1];s=np.sort(D,axis=1)[:,1:]
    low=np.floor(np.ldexp(s.astype(np.float64),24)).astype(np.int64)
    hi=np.ceil(np.ldexp(s.astype(np.float64),24)).astype(np.int64)
    # for an arbitrarily conditioned actual row: sorted dyadic endpoints
    pl=np.cumsum(low,axis=1);ph=np.cumsum(hi,axis=1)
    P=pl[:,ls-1];V=low[:,ls-1];F=ph[:,-1,None]-ph[:,rs-1];a=low[:,0]
    D[np.arange(len(D)),start+np.arange(len(D))]=np.inf
    near=np.argpartition(D,K-1,axis=1)[:,:K]
    vals=np.take_along_axis(D,near,axis=1)
    # deterministic ordering within candidate set; equal-rank tie is arbitrary but never affects soundness
    ix=np.lexsort((near,vals),axis=1);near=np.take_along_axis(near,ix,axis=1);vals=np.take_along_axis(vals,ix,axis=1)
    return dict(P=P,V=V,F=F,a=a,near=near,dlow=np.floor(np.ldexp(vals.astype(np.float64),24)).astype(np.int64),dhi=np.ceil(np.ldexp(vals.astype(np.float64),24)).astype(np.int64))
def coupled(n,ls,rs,P,V,F,u,a,edges,dlow,dhi,slack):
    arr=[np.ascontiguousarray(x,dtype=np.int64) for x in (ls,rs,P,V,F,u,a,edges,dlow,dhi)]
    out=np.zeros((len(edges),3),dtype=np.int64)
    assert lib.coupled(n,len(ls),len(edges),*arr,slack,out)==0
    return out
def rowpy(p,k,f,l,r,n,d,ui):
    a=max(int(p)*r,(int(p)+max(0,d-int(k)))*l)*(n-1-r);b=int(f)*l*r
    return min(ui,-(-((b-a)*Q)//max(a,b)) if max(a,b) else 0)
def pairpy(n,ls,rs,p,i,j,dl,dh,slack,u):
    same=max(rowpy(p['P'][i,z],p['V'][i,z],p['F'][i,z],int(l),int(r),n,dl,int(u[i]))+rowpy(p['P'][j,z],p['V'][j,z],p['F'][j,z],int(l),int(r),n,dl,int(u[j])) for z,(l,r) in enumerate(zip(ls,rs)))
    m=int(p['a'][i]);k=int(p['a'][j]);delta=dh+slack;den=(delta+m)*(delta+k)
    di=min(int(u[i]+u[j]),max(Q,2*Q-2*math.isqrt(Q*Q*m*k//den)) if den else 2*Q)
    def boundary(a,b):
        z=delta+b;w=delta+a
        if not z or not w:return 0
        if z*z>=a*w:return Q*a//z+Q*b//w
        return max(0,2*math.isqrt(Q*Q*a//w)-(-(-Q*delta//w)))
    di=min(di,max(Q,2*Q-min(boundary(m,k),boundary(k,m))))
    return same,di,max(0,int(u[i]+u[j])-max(same,di))
def tests():
    from scipy.spatial.distance import cdist
    from itertools import combinations
    rng=np.random.default_rng(202606)
    count=0;parity=0
    for n in range(4,10):
      for _ in range(6):
        X=rng.integers(0,20,(n,3)).astype(float);D=cdist(X,X,'cityblock').astype(np.float32)
        ls,rs=bands(n);p=make_profile(D,ls,rs,0,min(3,n-1));u=np.full(n,Q,np.int64)
        edges=np.array(list(combinations(range(n),2)),np.int64);dd=np.array([int(D[i,j])*2**24 for i,j in edges],np.int64)
        out=coupled(n,ls,rs,p['P'],p['V'],p['F'],u,p['a'],edges,dd,dd,0)
        for e,(i,j) in enumerate(edges):
            assert tuple(out[e])==pairpy(n,ls,rs,p,int(i),int(j),int(dd[e]),int(dd[e]),0,u);parity+=1
        def partitions(rem):
            if not rem:yield [];return
            if len(rem)<2:return
            a,*b=rem
            for m in range(1,len(rem)):
                for ss in combinations(b,m):
                    rest=[x for x in b if x not in ss]
                    for tail in partitions(rest):yield [[a,*ss],*tail]
        for blocks in partitions(list(range(n))):
          if len(blocks)<2:continue
          from fractions import Fraction as R
          cl={x:z for z,g in enumerate(blocks) for x in g};v=[]
          for i in range(n):
            g=blocks[cl[i]]
            a=R(sum(int(D[i,j]) for j in g),len(g)-1)
            b=min(R(sum(int(D[i,j]) for j in h),len(h)) for z,h in enumerate(blocks) if z!=cl[i])
            v.append((b-a)/max(a,b) if max(a,b) else R(0))
          for e,(i,j) in enumerate(edges):
            assert (v[i]+v[j])*Q<=int(out[e,0 if cl[i]==cl[j] else 1]);count+=1
    print('PASS',parity,count,flush=True)

if __name__=='__main__':tests()
