"""Reciprocity and transitivity cuts on count-shifted row certificates.
Sparse deterministic candidates. Numerical pilot (exact algebra test separate).
"""
import numpy as np,json,time,sys
from numba import njit
from scipy.optimize import minimize_scalar,linprog
from scipy.sparse import coo_matrix
from silhouette_pilot import setup
from original_protocol import load,ref
from scipy.spatial.distance import pdist,squareform
@njit
def forced(P,ds,t,j,inside,l):
    u=-1e300;n=len(ds)+1
    for a in t:
        if a==0:
            if not inside:u=max(u,-l)
            continue
        W=P[a]
        if inside and j>a:W+=ds[j-1]-ds[a-1]
        if not inside and j<=a:W+=ds[a]-ds[j-1]
        a0=W/a;b0=max(0.,(P[-1]-W)/(n-1-a))
        v=(b0-a0)/max(a0,b0) if max(a0,b0)>0 else 0.
        u=max(u,v-l/(a+1))
    return u
@njit
def regret_batch(P,ds,t,ranks,pref,u,edges,l):
    z=np.empty(len(edges))
    for p in range(len(edges)):
        i,j=edges[p]
        z[p]=max(0.,u[i]-forced(P[i],ds[i],t,ranks[i,j],not pref[i,j],l))
    return z
def pack(n,edges,loss):
    order=np.argsort(loss)[::-1];used=set();greedy=0.
    for idx in order:
        a=edges[idx]
        if not used.intersection(a):used.update(a);greedy+=loss[idx]
    if not len(edges):return 0.,0.,0
    rr=[];cc=[]
    for j,a in enumerate(edges):rr.extend(a);cc.extend([j]*len(a))
    C=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(n,len(edges))).tocsr()
    lp=linprog(-loss,A_ub=C,b_ub=np.ones(n),bounds=(0,1),method='highs',options={'time_limit':30.})
    if lp.success:
        x=np.maximum(lp.x,0)
        x/=max(1.,float((C@x).max()))*(1+1e-12)
        return greedy,max(greedy,float(x@loss)),int(lp.success)
    return greedy,greedy,0
def run(D,k,q,limit=100000):
    n=len(D);st=time.perf_counter();P,ds,t,opt,u,ranks,S=setup(D)
    eligible=(t>=q-1)&(t<=n-(k-1)*q-1);t=t[eligible];S=S[:,eligible]
    inv=1/(t+1)
    def fun(l):return (S-l*inv).max(1).mean()+l*k/n
    l=float(minimize_scalar(fun,bounds=(-n*n,n*n),method='bounded').x)
    Z=S-l*inv;u=Z.max(1);opt=t[Z.argmax(1)];pref=ranks<=opt[:,None];np.fill_diagonal(pref,False)
    # all asymmetric pairs up to deterministic cap; rank margins prioritize substantial directional disagreements
    aa,bb=np.where(np.triu(pref!=pref.T,1));Npair=len(aa)
    if len(aa)>limit:
        priority=np.minimum(np.abs(ranks[aa,bb]-opt[aa]),np.abs(ranks[bb,aa]-opt[bb]))
        chosen=np.argsort(priority,kind='stable')[-limit:];aa=aa[chosen];bb=bb[chosen]
    pair_edges=list(zip(aa.tolist(),bb.tolist()))
    # enumerate triangles centered at j, among at most 12 nearest mutual neighbors.
    triangle_set=set()
    for j in range(n):
        c=np.flatnonzero(pref[j]&pref[:,j]);c=c[np.argsort(ranks[j,c],kind='stable')[:12]]
        for ia,i in enumerate(c):
            for k2 in c[ia+1:]:
                if not pref[i,k2] and not pref[k2,i]:
                    triangle_set.add(tuple(sorted([int(i),j,int(k2)])))
    triangles=sorted(triangle_set)[:limit]
    # Only compute regrets for nodes/edges used by 2- or 3-node cuts.
    ed=set()
    for a,b in pair_edges:ed.update([(a,b),(b,a)])
    for a,b,c in triangles:ed.update([(a,b),(b,a),(a,c),(c,a),(b,c),(c,b)])
    es=np.array(sorted(ed),dtype=np.int64).reshape(-1,2)
    losses=regret_batch(P,ds,t,ranks,pref,u,es,l)
    L={tuple(e):z for e,z in zip(es,losses)}
    pv=[min(L[a,b],L[b,a]) for a,b in pair_edges]
    tv=[min(L[a,b]+L[b,a],L[a,c]+L[c,a],L[b,c]+L[c,b]) for a,b,c in triangles]
    E=[];W=[]
    for e,d in zip(pair_edges+triangles,pv+tv):
        if d>1e-10:E.append(e);W.append(d)
    g,f,ok=pack(n,E,np.array(W))
    _,f2,ok2=pack(n,[e for e,d in zip(pair_edges,pv) if d>1e-10],np.array([d for d in pv if d>1e-10]))
    base=fun(l)
    return dict(k=k,q=q,dual=base,shift_pair=base-f2/n,shift_triangle=base-f/n,greedy=base-g/n,lambda_=l,raw_pairs=Npair,pairs=len(pair_edges),triangles=len(triangles),positive=len(E),lp_ok=ok,lp_pair_ok=ok2,secs=time.perf_counter()-st)
if __name__=='__main__':
    name=sys.argv[1];k,q,*_=ref[name];X,metric=load(name);D=squareform(pdist(X,metric=metric))
    r=run(D,k,q);json.dump(r,open('conflict_shift_'+name+'.json','w'),indent=2);print(name,r,flush=True)
