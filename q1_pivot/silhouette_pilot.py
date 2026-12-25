import numpy as np, json, time, itertools,sys
from scipy.spatial.distance import pdist,squareform
from scipy.optimize import linprog,linear_sum_assignment
from scipy.sparse import coo_matrix
from sklearn.datasets import load_iris,load_wine,load_breast_cancer,load_digits
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from numba import njit
from silhouette_upper_bound import upper_bound_samples

def phi(a,b):
    return np.divide(b-a,np.maximum(a,b),out=np.zeros(np.broadcast_shapes(np.shape(a),np.shape(b))),where=np.maximum(a,b)>0)
def setup(D,m=1,profile=None):
    n=len(D); idx=np.argsort(np.where(np.eye(n,dtype=bool),np.inf,D),axis=1)
    ds=np.take_along_axis(D,idx[:,:-1],axis=1)
    P=np.concatenate((np.zeros((n,1)),np.cumsum(ds,axis=1)),axis=1)
    t=np.arange(max(2,m)-1,n-m)
    if profile is not None:t=np.array(sorted(set(profile)-{1}))-1
    S=phi(P[:,t]/t,(P[:,-1,None]-P[:,t])/(n-1-t))
    if m==1 and (profile is None or 1 in profile):
        S=np.c_[np.zeros(n),S];t=np.r_[0,t]
    opt=t[np.argmax(S,axis=1)]; u=S.max(axis=1)
    ranks=np.argsort(idx,axis=1)+1
    return P,ds,t,opt,u,ranks,S
@njit
def force(P,ds,t,r,j,inside):
    best=-1.0;n=len(ds)+1
    for a in t:
        if a==0:
            if not inside:best=max(best,0.0)
            continue
        W=P[a]
        if inside and j>a:W+=ds[j-1]-ds[a-1]
        if not inside and j<=a:W+=ds[a]-ds[j-1]
        a0=W/a;b0=max(0.0,(P[-1]-W)/(n-1-a))
        v=(b0-a0)/max(a0,b0) if max(a0,b0)>0 else 0.
        best=max(best,v)
    return best
@njit
def conflicts(P,ds,t,opt,u,ranks):
    n=len(u); ii=[]; jj=[]; vals=[]
    for i in range(n):
        for j in range(i+1,n):
            z=ranks[i,j]<=opt[i]; zz=ranks[j,i]<=opt[j]
            if z==zz:continue
            a=max(0.,u[i]-force(P[i],ds[i],t,ranks[i],ranks[i,j],not z))
            b=max(0.,u[j]-force(P[j],ds[j],t,ranks[j],ranks[j,i],not zz))
            d=min(a,b)
            if d>1e-10:
                ii.append(i);jj.append(j);vals.append(d)
    return np.array(ii,dtype=np.int64),np.array(jj,dtype=np.int64),np.array(vals,dtype=np.float64)
def bound(D,m=1,profile=None):
    n=len(D); st=time.perf_counter();P,ds,t,opt,u,ranks,S=setup(D,m,profile); t0=time.perf_counter()-st
    a,b,d=conflicts(P,ds,t,opt,u,ranks);t1=time.perf_counter()-st-t0
    used=np.zeros(n,bool); loss=0; count=0
    for k in np.argsort(d)[::-1]:
        if not (used[a[k]] or used[b[k]]): used[a[k]]=used[b[k]]=True;loss+=d[k];count+=1
    if len(d):
        C=coo_matrix((np.ones(2*len(d)),(np.r_[a,b],np.tile(np.arange(len(d)),2))),shape=(n,len(d))).tocsr()
        optlp=linprog(-d,A_ub=C,b_ub=np.ones(n),bounds=(0,1),method='highs')
        if optlp.success:
            w=np.maximum(optlp.x,0); w/=max(1,(C@w).max())*(1+1e-12)
            lp_loss=max(loss,float(w@d))
        else:lp_loss=loss
    else:lp_loss=loss
    cap=None
    if profile is not None:
        sz=np.concatenate([np.repeat(z-1,z) for z in profile]); col=np.searchsorted(t,sz)
        mat=S[:,col];i,j=linear_sum_assignment(mat,maximize=True); cap=float(mat[i,j].mean())
    return dict(old=float(u.mean()),greedy=float(u.mean()-loss/n),lp=float(u.mean()-lp_loss/n),capacity=cap,edges=len(d),matched=count,time_setup=t0,time_cuts=t1,time_total=time.perf_counter()-st,official=float(upper_bound_samples(D,m=profile if profile is not None else m).mean()))
def run():
    # warm up jit on a non-evaluation 5-row distance matrix.
    warm=squareform(pdist(np.arange(5.)[:,None]));bound(warm)
    for name,fn in [('wine',load_wine),('wdbc',load_breast_cancer),('iris',load_iris),('digits',load_digits)]:
        X=StandardScaler().fit_transform(fn().data); D=squareform(pdist(X)); lb=[];profile=None
        for k in range(2,7):
            z=KMeans(n_clusters=k,random_state=4259,n_init=10).fit_predict(X)
            lb.append(float(silhouette_score(D,z,metric='precomputed')))
            if k==3: profile=np.bincount(z).tolist()
        r=dict(name=name,n=len(X),lower=lb,profile=profile,unconstrained=bound(D),min3=bound(D,3),size=bound(D,profile=profile))
        print(json.dumps(r),flush=True)
        with open('silhouette_'+name+'.json','w') as f:json.dump(r,f,indent=2)
if __name__=='__main__':run()
