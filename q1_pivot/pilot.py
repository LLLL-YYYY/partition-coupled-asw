import os,sys,json,time,warnings
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix,diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from sklearn.datasets import load_iris,load_wine,load_breast_cancer,load_digits
from sklearn.metrics import adjusted_rand_score as ari,v_measure_score,silhouette_score
from ltcpy import LifetimeClustering
from sklearn.preprocessing import MinMaxScaler

def graph(x,r):
    g=cKDTree(x).query_ball_point(x,r,return_sorted=True)
    n=len(x); rows=[]; cols=[]
    g=[[int(j) for j in a if j!=i] for i,a in enumerate(g)]
    for i,a in enumerate(g): rows.extend([i]*len(a)); cols.extend(a)
    A=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n))
    assert (A!=A.T).nnz==0
    return A,g
def new(A,t):
    n=A.shape[0]; rr,cc=A.nonzero()
    hi=np.bincount(rr[t[cc]>t[rr]],minlength=n); lo=np.bincount(rr[t[cc]<t[rr]],minlength=n)
    inner=np.flatnonzero(lo>hi); seed=(lo>0)&(hi==0)
    m,comp=connected_components(A[inner][:,inner],directed=False)
    anchorcomp=np.unique(comp[seed[inner]])
    anchor=np.full(n,-1)
    for c,k in enumerate(anchorcomp): anchor[inner[comp==k]]=c
    C=len(anchorcomp)
    if not C: return np.full(n,-1)
    if C>250: raise RuntimeError("too many seed clusters")
    P=np.zeros((n,C+1),dtype=np.float64); P[anchor>=0,anchor[anchor>=0]]=1
    for level in np.unique(t)[::-1]:
        u=np.flatnonzero((t==level)&(anchor<0))
        if len(u)==0:continue
        B=A[u][:,u]; h=A[u][:,(t>=level)&((t>level)|(anchor>=0))]
        hidx=np.flatnonzero((t>=level)&((t>level)|(anchor>=0)))
        bd=np.asarray(h.sum(1)).ravel()
        num,sub=connected_components(B,directed=False)
        for i in range(num):
            subid=np.flatnonzero(sub==i); v=u[subid]
            if not (bd[subid]>0).any(): P[v,-1]=1;continue
            D=np.asarray(B[subid][:,subid].sum(1)).ravel()+bd[subid]
            M=diags(D)-B[subid][:,subid]
            rhs=h[subid]@P[hidx]
            out=spsolve(M.tocsc(),rhs)
            out=np.asarray(out).reshape(len(v),C+1)
            if np.max(np.abs(M@out-rhs))>1e-6 or np.min(out)<-1e-7 or np.max(np.abs(out.sum(1)-1))>1e-6:raise ValueError("Dirichlet residual")
            P[v]=out
    best=np.argmax(P,axis=1); top=np.sort(P,axis=1)
    y=np.where((best==C)|(top[:,-1]-top[:,-2]<=1e-10),-1,best)
    return y

def stats(x,y,z):
    c=len(np.unique(z[z>=0])); cov=float((z>=0).mean())
    score=None
    if c>=2 and cov>=.5:
        try:score=float(silhouette_score(x,z,sample_size=min(2000,len(x)),random_state=4259))
        except ValueError:pass
    return dict(ari=float(ari(y,z)),v=float(v_measure_score(y,z)),coverage=cov,clusters=c,sil=score)
def eval1(x,y,r):
    start=time.perf_counter(); A,g=graph(x,r)
    a=LifetimeClustering(r); a.fit_with(g); t=np.array(a.lifetimes_); z0=np.array(a.labels_)
    elapsed=time.perf_counter()-start
    st=time.perf_counter(); z1=new(A,t); candtime=time.perf_counter()-st
    return (z0,z1), dict(radius=r,edges=A.nnz//2,ref_time=elapsed,assignment_time=candtime,ref=stats(x,y,z0),new=stats(x,y,z1))
def ds():
    for name,f in [('iris',load_iris),('wine',load_wine),('wdbc',load_breast_cancer),('digits',load_digits)]:
        d=f(); yield name,d.data,d.target,'real'
    for name in ['flame','mspsc5']:
        a=np.loadtxt('ltc_author/assets/'+name+'.txt');yield name,a[:,:-1],a[:,-1],'author_artificial'
def run():
    rng=np.random.default_rng(4259)
    for name,x,y,kind in ds():
        x=MinMaxScaler().fit_transform(x).astype('float64')
        dist=cKDTree(x).query(x,k=33)[0]
        rs=np.unique([np.quantile(dist[:,k],q) for k in [4,8,16,32] for q in [.25,.5,.75]])
        rs=rs[rs>0]; out=[]; preds=[]
        for r in rs:
            try:
                p,row=eval1(x,y,float(r));out.append(row);preds.append(p)
            except Exception as e:out.append(dict(radius=float(r),error=repr(e)));preds.append(None)
        eligible=[i for i,row in enumerate(out) if row.get('ref',{}).get('sil') is not None]
        elig_new=[i for i,row in enumerate(out) if row.get('new',{}).get('sil') is not None]
        ir=max(eligible,key=lambda i:out[i]['ref']['sil']) if eligible else None
        ic=max(elig_new,key=lambda i:out[i]['new']['sil']) if elig_new else None
        permutation=[]
        if ir is not None:
            for _ in range(5):
                perm=rng.permutation(len(x));p,_=eval1(x[perm],y[perm],out[ir]['radius'])
                permutation.append([dict(ari=float(ari(preds[ir][i][perm],p[i])),noise_agree=float(np.mean((preds[ir][i][perm]<0)==(p[i]<0)))) for i in [0,1]])
        rec=dict(dataset=name,kind=kind,shape=x.shape,rows=out,ref_selected=ir,new_selected=ic,permutation=permutation)
        with open(name+'.json','w') as f:json.dump(rec,f,indent=2)
        print(name, 'selected', None if ir is None else out[ir]['ref'],None if ic is None else out[ic]['new'],'perm',permutation,flush=True)
if __name__=='__main__':run()
