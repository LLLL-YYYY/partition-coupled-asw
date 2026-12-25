import numpy as np,json,hashlib,sys
from pathlib import Path
from scipy.spatial.distance import pdist,squareform
from pair_analytic06 import *
from small_analytic_panel06 import specific_bands
from fractional_pair06 import greedy
from cross_mass_cert import ratio_grid
import pandas as pd
def bounds(D,q):
 n=len(D);lo=np.floor(np.ldexp(D,24)).astype(np.int64);hi=np.ceil(np.ldexp(D,24)).astype(np.int64)
 pl=np.cumsum(np.sort(lo,axis=1),axis=1);ph=np.cumsum(np.sort(hi,axis=1),axis=1);th=ph[:,-1];tl=pl[:,-1]
 t=np.arange(max(1,q-1),n-q,dtype=np.int64)
 a=pl[:,t]*(n-1-t);b=(th[:,None]-ph[:,t])*t;u=ratio_grid(b-a,np.maximum(a,b),True).max(1)
 a=ph[:,t]*(n-1-t);b=(tl[:,None]-pl[:,t])*t;l=ratio_grid(b-a,np.maximum(a,b),False).max(1)
 if q==1:u=np.maximum(0,u);l=np.maximum(0,l)
 ls,rs=specific_bands(n,q);p=make_profile(D,ls,rs,0,min(12,n-1));p['a']=pl[:,ls[0]]//ls[0]
 return lo,hi,u,l,ls,rs,p
def triad(D,name,q):
 n=len(D);lo,hi,u,l,ls,rs,p=bounds(D,q)
 groups=[]
 for i,J in enumerate(p['near']):
    ii,jj=np.triu_indices(len(J),k=1);dist=D[J[ii],J[jj]]
    a,b=J[ii],J[jj];order=np.lexsort((np.maximum(a,b),np.minimum(a,b),-dist));x=order[0]
    groups.append(sorted([i,int(a[x]),int(b[x])]))
 G=np.unique(np.array(groups,np.int64),axis=0);pairs=np.concatenate([G[:,[0,1]],G[:,[0,2]],G[:,[1,2]]]);E,ix=np.unique(pairs,axis=0,return_inverse=True);ix=ix.reshape(3,len(G)).T
 dl=lo[E[:,0],E[:,1]];dh=np.empty(len(E),np.int64)
 for a in range(0,len(E),256):
    i,j=E[a:a+256].T;dh[a:a+len(i)]=np.maximum((hi[i]-lo[j]).max(1),(hi[j]-lo[i]).max(1))
 out=coupled(n,ls,rs,p['P'],p['V'],p['F'],u,p['a'],E,dl,dh,0)
 vals=[]
 # each triplet partition relation: (12,13,23) all same; all different; one same.
 for rel in [(0,0,0),(1,1,1),(0,1,1),(1,0,1),(1,1,0)]:
    v=np.column_stack([out[ix[:,i],rel[i]] for i in range(3)])
    upper=np.minimum.reduce([(v.sum(1)+1)//2,v[:,0]+u[G[:,2]],v[:,1]+u[G[:,1]],v[:,2]+u[G[:,0]],u[G].sum(1)])
    vals.append(upper)
 loss=np.maximum(0,u[G].sum(1)-np.max(vals,axis=0))
 order=np.lexsort((G[:,2],G[:,1],G[:,0],-loss));used=set();sel=[]
 for e in order:
    if loss[e]<=0:break
    a,b,c=map(int,G[e])
    if any(x in used for x in (a,b,c)):continue
    used.update([a,b,c]);sel.append(int(e))
 # arbitrary-integer re-evaluation of all selected pair branches and triplet aggregation
 for e in sel:
    v=[]
    for f in ix[e]:
        i,j=map(int,E[f]);r=pairpy(n,ls,rs,p,i,j,int(dl[f]),int(dh[f]),0,u);assert tuple(out[f])==r;v.append(r)
    a,b,c=map(int,G[e]);tops=[]
    for ra,rb,rc in [(0,0,0),(1,1,1),(0,1,1),(1,0,1),(1,1,0)]:
        x,y,z=v[0][ra],v[1][rb],v[2][rc];tops.append(min((x+y+z+1)//2,x+int(u[c]),y+int(u[b]),z+int(u[a]),int(u[a]+u[b]+u[c])))
    assert int(loss[e])==int(u[a]+u[b]+u[c])-max(tops)
 lossn=int(loss[sel].sum());upper=int(u.sum())-lossn;ref=int(l.sum());o=dict(name=name,q=q,n=n,groups=len(G),positive=int((loss>0).sum()),selected=len(sel),reference_lower=ref/(n*Q),upper=upper/(n*Q),rel=(ref-upper)/ref,loss=lossn,strict=upper<ref,selected_replay=len(sel),D_sha=hashlib.sha256(D.tobytes()).hexdigest())
 np.savez_compressed(f'triad06_{name}_q{q}.npz',G=G,edges=E,edge_index=ix,out=out,select=sel,loss=loss,u=u,ls=ls,rs=rs)
 print(o,flush=True);return o
def car():
 C=pd.read_csv('fresh_data06/car/car.data',header=None).iloc[:,:-1];X=np.column_stack([pd.factorize(C[c],sort=True)[0] for c in C.columns]).astype(float);return squareform(pdist(X,'hamming'))
if __name__=='__main__':
 D=car();out=[triad(D,'car',q) for q in (1,2)];json.dump(out,open('triad_car06.json','w'),indent=2)
