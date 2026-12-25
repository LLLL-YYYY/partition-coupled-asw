"""Largest-cluster capacity and shared cross-mass upper bounds for general k.
All numeric pilot, exact proof & tests separate. Choice of largest cluster arbitrary.
"""
import numpy as np,json,time
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist,squareform
from sklearn.datasets import load_iris,load_wine,load_breast_cancer,load_digits
from sklearn.preprocessing import StandardScaler
from silhouette_pilot import setup
from cross_mass import top
def run(D,ks=(2,3,4,5,6),min_size=1):
    n=len(D);N=n-1;P,ds,t,opt,u,ranks,S=setup(D)
    T=P[:,-1];nz=T>0;norm=np.divide(1,T,out=np.zeros_like(T),where=nz)
    C=norm@D;prefix=P*norm[:,None]
    rs=[]
    for k in ks:
        st=time.perf_counter()
        # sizes allowed under min-size constraint, use dual for all rows.
        sizes=np.arange(min_size,n-(k-1)*min_size+1)
        V=S[:,sizes-1]
        def vdual(l):return ((V-l/sizes).max(axis=1).sum()+l*k)/n
        lam=float(minimize_scalar(vdual,bounds=(-n*n,n*n),method='bounded',options={'xatol':1e-8}).x)
        dual=float(min(vdual(0),vdual(lam)))
        # global lambda choices are proposals. For each largest size, take best feasible upper.
        lams=sorted(set([0.,lam,0.5*lam,2*lam,4*lam]))
        adj=[np.maximum.accumulate(S[:,min_size-1:]-l/np.arange(min_size,n),axis=1) for l in lams]
        rows=[]
        for m in range((k-1)*min_size,n-int(np.ceil(n/k))+1):
            L=n-m; A=L-1
            cap=min(L,m-(k-2)*min_size)
            if cap<min_size or L<min_size:continue
            if L==1:
                rows.append(dict(m=m,cap=0.,cross=0.,lambda_=None,beta=None));continue
            b=S[:,L-1]
            bestcap=float('inf'); bestcross=float('inf');bestl=None;bestbeta=None;bestcapl=None
            # shared outside-union row mass lower limit, independent of number of outside clusters.
            # internal set is outside union with m vertices, not their actual clusters.
            c1=C-prefix[:,m-1]
            beta_lim=1-m/(2*N)
            for l,pr in zip(lams,adj):
                a=pr[:,cap-min_size];other=l*(k-1)
                cv=(b.sum()+top(a-b,m)+other)/n
                if cv<bestcap:bestcap=cv;bestcapl=l
                # cheap beta grid, no tuning to outcomes. Any choice sound.
                for beta in (beta_lim,beta_lim*.85,beta_lim*.7,beta_lim*.55,beta_lim*.4,beta_lim*.25):
                    c=1+m/A-2*N*beta/A;h=N*N*beta*beta/(A*m)
                    cvec=c*nz
                    x=(cvec.sum()+top(a-cvec+h*c1,m)+other)/n
                    if x<bestcross:bestcross=x;bestl=l;bestbeta=beta
            rows.append(dict(m=m,cap=bestcap,cross=min(bestcap,bestcross),lambda_=bestl,lambda_cap=bestcapl,beta=bestbeta))
        if not rows:continue
        r=dict(k=k,min_size=min_size,global_lambda=lam,old=float(vdual(0)),dual=dual,largest_cap=min(dual,max(z['cap'] for z in rows)),largest_cross=min(dual,max(z['cross'] for z in rows)),cross_m=max(rows,key=lambda z:z['cross'])['m'],secs=time.perf_counter()-st,rows=rows)
        rs.append(r)
    return rs
if __name__=='__main__':
    for name,fn in [('iris',load_iris),('wine',load_wine),('wdbc',load_breast_cancer),('digits',load_digits)]:
        D=squareform(pdist(StandardScaler().fit_transform(fn().data)))
        r=run(D,ks=(2,3,4,5,6),min_size=1)
        json.dump(r,open('largest_cluster_'+name+'.json','w'),indent=2)
        print(name,[{k:v for k,v in x.items() if k!='rows'} for x in r],flush=True)
