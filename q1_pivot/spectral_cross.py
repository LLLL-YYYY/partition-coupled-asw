"""Bipartition shared normalized cut spectral upper relaxation pilot.
FLOAT only eigenvalue proposal, rigorous certification future.
"""
from scipy.linalg import eigh
from scipy.optimize import minimize
import numpy as np,json,time,sys
from scipy.spatial.distance import pdist,squareform
from cross_mass import run,top
from original_protocol import load,ref
def spectral(D,q=1):
    n=len(D);N=n-1;T=D.sum(axis=1);nz=T>0
    R=np.divide(D,T[:,None],out=np.zeros_like(D),where=T[:,None]>0)
    C=R.sum(axis=0);A=(R+R.T)/2;g=A.sum(axis=1);M=float(nz.sum())
    Ac=A-g[:,None]/n-g[None,:]/n+M/n**2
    ell=float(eigh(Ac,subset_by_index=[0,0],check_finite=False,eigvals_only=True)[0])
    result=[]
    r0=run(D)
    for m in range(q,n//2+1):
        row=r0['rows'][m-1]
        if m==1:result.append(dict(m=m,prev=row['cross'],spectral=row['cross'],raw=row['cross']));continue
        L=n-m;mu=m/n
        def val(betas):
            b1,b2=betas # large,small
            cL=1+m/(L-1)-2*N*b1/(L-1);hL=N*N*b1*b1/((L-1)*m)
            cS=1+L/(m-1)-2*N*b2/(m-1);hS=N*N*b2*b2/((m-1)*L)
            cv=cL*M+(hL+hS)*(mu*mu*M-ell*m*(1-mu))
            v=(cS-cL+hS)*nz+hL*C-2*mu*(hL+hS)*g
            return float((cv+top(v,m))/n)
        l1=1-m/(2*N);l2=1-L/(2*N)
        opts=[(val((l1*a,l2*b)),l1*a,l2*b) for a in [.4,.6,.8,1.] for b in [.4,.6,.8,1.]]
        best=min(opts);o=minimize(val,[best[1],best[2]],bounds=[(0,l1),(0,l2)],method='Nelder-Mead',options={'maxiter':35})
        if o.fun<best[0]:best=(float(o.fun),float(o.x[0]),float(o.x[1]))
        result.append(dict(m=m,prev=row['cross'],spectral=min(row['cross'],best[0]),raw=best[0],beta1=best[1],beta2=best[2]))
    return dict(n=n,q=q,eig_min=ell,prev=max(x['prev'] for x in result),new=max(x['spectral'] for x in result),raw_max=max(x['raw'] for x in result),rows=result)
if __name__=='__main__':
    name=sys.argv[1];X,metric=load(name);D=squareform(pdist(X,metric=metric));k,q,*_=ref[name];assert k==2
    z=spectral(D,q);json.dump(z,open('spectral_cross_'+name+'.json','w'),indent=2);print(name,{k:v for k,v in z.items() if k!='rows'},flush=True)
