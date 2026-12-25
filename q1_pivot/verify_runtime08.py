"""Paired unrestricted benchmark, same matrix and minimum size, no file I/O timed.
Reconstruction of the Phase06 small-panel analytic greedy certificate.
Reference code: Hugo Strang and Tai Dinh, pinned commit 4cf229ca92e1bbe72b14ee00043f57b468afb1fc.
The published routine is numerical; the integer-grid lower/upper enclosure establishes strict reductions.
"""
import hashlib,json,platform,time,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist,squareform
from silhouette_upper_bound import upper_bound
from small_analytic_panel06 import orig,ind,specific_bands
from cross_mass_cert import ratio_grid
from pair_analytic06 import Q,make_profile,coupled,pairpy
from fractional_pair06 import greedy

def certificate(D,q):
    st=time.perf_counter()
    n=len(D);assert 1<=q<=n//2 and D.dtype==np.float64 and np.isfinite(D).all() and np.all(D>=0) and np.array_equal(D,D.T) and not np.any(np.diag(D))
    assert n*n*max(1,float(D.max()))*2**24<2**60
    lo=np.floor(np.ldexp(D,24)).astype(np.int64);hi=np.ceil(np.ldexp(D,24)).astype(np.int64)
    sl=np.sort(lo,axis=1);sh=np.sort(hi,axis=1);pl=np.cumsum(sl,axis=1);ph=np.cumsum(sh,axis=1);th=ph[:,-1];tl=pl[:,-1]
    t=np.arange(max(1,q-1),n-q,dtype=np.int64)
    aa=pl[:,t]*(n-1-t);bb=(th[:,None]-ph[:,t])*t
    U=ratio_grid(bb-aa,np.maximum(aa,bb),True)
    aa=ph[:,t]*(n-1-t);bb=(tl[:,None]-pl[:,t])*t
    L=ratio_grid(bb-aa,np.maximum(aa,bb),False)
    u=U.max(1);l=L.max(1)
    if q==1:u=np.maximum(0,u);l=np.maximum(0,l)
    t1=time.perf_counter()
    ls,rs=specific_bands(n,q);p=make_profile(D,ls,rs,0,min(12,n-1));p['a']=pl[:,ls[0]]//ls[0]
    I=np.repeat(np.arange(n),p['near'].shape[1]);J=p['near'].ravel();aa=np.minimum(I,J);bb=np.maximum(I,J);_,take=np.unique(aa*n+bb,return_index=True)
    E=np.c_[aa[take],bb[take]];dl=lo[E[:,0],E[:,1]]
    dh=np.empty(len(E),np.int64)
    for a in range(0,len(E),256):
       i,j=E[a:a+256].T
       dh[a:a+len(i)]=np.maximum((hi[i]-lo[j]).max(1),(hi[j]-lo[i]).max(1))
    t2=time.perf_counter()
    out=coupled(n,ls,rs,p['P'],p['V'],p['F'],u,p['a'],E,dl,dh,0);w=greedy(n,E,out);sel=np.flatnonzero(w)
    cap=np.zeros(n,np.int64);np.add.at(cap,E[:,0],w);np.add.at(cap,E[:,1],w);assert np.all(cap<=2) and np.all(w>=0)
    loss=int(out[sel,2].sum());ub=int(u.sum())-loss;refl=int(l.sum())
    t3=time.perf_counter()
    for e in sel:
       i,j=map(int,E[e]);assert tuple(out[e])==pairpy(n,ls,rs,p,i,j,int(dl[e]),int(dh[e]),0,u)
    t4=time.perf_counter()
    return dict(reference_lower_num=refl,reference_upper_num=int(u.sum()),upper_num=ub,selected=len(sel),edges=len(E),den=n*Q,
       seconds=t3-st,reference_enclosure_seconds=t1-st,profile_and_row_difference_seconds=t2-t1,edge_and_pack_seconds=t3-t2,independent_replay_seconds=t4-t3,total_with_replay=t4-st)
def main():
    prior=json.load(open('small_analytic_panel06.json'))
    originals=set('ceramic wine wdbc customers heart dermatology rna optdigits'.split())
    records=[]
    # Force JIT warm-up out of the timed section, both methods receive the same data.
    warm=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:]).astype(np.float64)
    for q in [1,2]:upper_bound(warm,m=q);certificate(warm,q)
    for name in dict.fromkeys(p['name'] for p in prior):
        if name in originals:X,metric=orig(name)
        else:X,metric=ind(name),'euclidean'
        st=time.perf_counter();D=squareform(pdist(X,metric=metric));distance_seconds=time.perf_counter()-st
        sha=hashlib.sha256(D.tobytes()).hexdigest()
        for p in [p for p in prior if p['name']==name]:
            q=p['q'];assert sha==p['D_sha'],(name,'D hash mismatch')
            reps=[];raw=[]
            for j in range(3):
                if j%2:
                    b=certificate(D,q);st=time.perf_counter();v=float(upper_bound(D,m=q));a=time.perf_counter()-st
                else:
                    st=time.perf_counter();v=float(upper_bound(D,m=q));a=time.perf_counter()-st;b=certificate(D,q)
                for key in ('reference_lower_num','reference_upper_num','upper_num','selected','edges','den'):assert b[key]==p[key],(name,q,key,b[key],p[key])
                # Author's floating result need not be itself an outward certificate.
                assert b['reference_lower_num']/b['den']-1e-12<=v<=b['reference_upper_num']/b['den']+1e-12,(name,q,v,b)
                reps.append(b);raw.append(dict(seconds=a,author_value=v))
            r=dict(name=name,n=len(D),q=q,D_sha=sha,distance_seconds=distance_seconds,reference_lower=p['reference_lower'],new_upper=p['upper'],relative_reduction=p['rel'],raw=raw,runs=reps)
            for key in ('seconds','reference_enclosure_seconds','profile_and_row_difference_seconds','edge_and_pack_seconds','independent_replay_seconds','total_with_replay'):r[key+'_median']=float(np.median([a[key] for a in reps]))
            r['author_seconds_median']=float(np.median([a['seconds'] for a in raw]))
            r['time_ratio']=r['seconds_median']/r['author_seconds_median']
            records.append(r);print(name,q,'ratio',r['time_ratio'],'new',p['upper'],flush=True)
            json.dump(dict(platform=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0].strip(': \t'),versions=dict(numpy=np.__version__),author_commit='4cf229ca92e1bbe72b14ee00043f57b468afb1fc',records=records),open('unrestricted_runtime08.json','w'),indent=2)
    print('COMPLETE',len(records),flush=True)
if __name__=='__main__':main()
