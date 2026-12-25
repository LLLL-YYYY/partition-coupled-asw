"""Bipartition cross-mass shared certificate pilot.
D nonnegative symmetric zero diagonal; exact objective ASW of D, k=2.
All bounds use identical m constraint. Float pilot only (exact test separate).
"""
import numpy as np,time,json
from scipy.spatial.distance import pdist,squareform
from sklearn.datasets import load_iris,load_wine,load_breast_cancer,load_digits
from sklearn.preprocessing import StandardScaler
from silhouette_pilot import setup, phi
from scipy.optimize import minimize_scalar

def top(v,m):
    return np.partition(v,len(v)-m)[-m:].sum()

def run(D):
    st=time.perf_counter()
    n=len(D);N=n-1
    P,ds,t,opt,u,ranks,S=setup(D)
    T=P[:,-1];nz=T>0
    norm=np.divide(1,T,out=np.zeros_like(T),where=nz)
    C=norm@D
    prefix=P*norm[:,None]
    rows=[]
    # exact singleton side: compute all candidates, assign singleton's silhouette=0.
    mono=phi((T[:,None]-D)/(n-2),D)
    np.fill_diagonal(mono,0)
    singleton=mono.sum(axis=0)/n
    singmax=singleton.max()
    for m in range(1,n//2+1):
        st0=time.perf_counter()
        a=S[:,m-1];b=S[:,n-m-1]
        independent=np.maximum(a,b).mean()
        cap=(b.sum()+top(a-b,m))/n
        if m==1:
            rows.append(dict(m=m,ind=float(independent),cap=float(cap),cross=float(singmax),cross_raw=float(singmax),beta=None,secs=time.perf_counter()-st0));continue
        A=n-m-1
        c1=C-prefix[:,m-1]
        def evaluation(beta):
            c=1+m/A-2*N*beta/A
            h=N*N*beta*beta/(A*m)
            cv=c*nz
            return (cv.sum()+top(a-cv+h*c1,m))/n
        beta_lim=1-m/(2*N)
        # any beta in [0,beta_lim] valid; minimizer is a proposal.
        o=minimize_scalar(evaluation,bounds=(0,beta_lim),method='bounded',options={'xatol':1e-6})
        bs=[0.,beta_lim,float(o.x)]
        best=min(bs,key=evaluation)
        raw=evaluation(best)
        rows.append(dict(m=m,ind=float(independent),cap=float(cap),cross=float(min(cap,raw)),cross_raw=float(raw),beta=best,secs=time.perf_counter()-st0))
    out=dict(n=n,rows=rows,ind=float(max(z['ind'] for z in rows)),cap=float(max(z['cap'] for z in rows)),cross=float(max(z['cross'] for z in rows)),cross_m=max(rows,key=lambda z:z['cross'])['m'],sing=float(singmax),singleton_idx=int(singleton.argmax()),secs=time.perf_counter()-st)
    return out
if __name__=='__main__':
    for name,fn in [('iris',load_iris),('wine',load_wine),('wdbc',load_breast_cancer),('digits',load_digits)]:
        X=StandardScaler().fit_transform(fn().data);D=squareform(pdist(X));r=run(D);json.dump(r,open('cross_mass_'+name+'.json','w'),indent=2);print(name,{k:v for k,v in r.items() if k!='rows'},flush=True)
