"""Full ALOI q=2 exact certificate replay, with same-D paired row-profile timing.
One full run per original view; 32 prespecified blocks per view timed on split vs
fused construction, alternating order. No claim of same-machine full baseline
speedup. Verify every source block and exact previously frozen greedy numerator.
"""
import ctypes as C,hashlib,json,time,sys,resource
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from exact_cityblock05 import ExactCityblock
from pair_analytic06 import make_profile,coupled,pairpy,bands,Q
from fused_pair12 import profile,L
from small_analytic_panel06 import specific_bands
from urllib.request import urlretrieve
fp=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')
ip=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
S=C.CDLL(str(Path('split_pointwise12_lib.so').resolve()))
S.split_pointwise.argtypes=[fp,C.c_int,C.c_int,C.c_int,ip,ip];S.split_pointwise.restype=C.c_int

def load_view(view):
    archived=Path('aloi_recovered12')/view/'X.npy'
    if archived.exists():
        # Authorized exact previous scientific witness; run() independently checks X SHA.
        return np.load(archived)
    name=f'aloi-hsb-{view}.csv.gz';spec=json.load(open('ALOI_SOURCE_MANIFEST.json'))['archives'][name]
    root=Path('aloi_data');root.mkdir(exist_ok=True);p=root/name
    if not p.exists():urlretrieve('https://zenodo.org/records/6355684/files/'+name+'?download=1',p)
    b=p.read_bytes();assert hashlib.md5(b).hexdigest()==spec['publisher_md5'] and hashlib.sha256(b).hexdigest()==spec['verified_sha256']
    # Exact previous parse/sample protocol.
    df=pd.read_csv(p,sep=r'\s+',header=None,engine='python');df['class']=df.iloc[:,-1].str.extract(r'(\d+)',expand=False)
    df=df[df['class'].notna()];df['class']=df['class'].astype(int)
    df=df.groupby('class',group_keys=False).apply(lambda g:g.sample(n=40,random_state=42)).reset_index(drop=True)
    X=df.iloc[:,:125 if view=='5x5x5' else 504].to_numpy(dtype=np.float32)
    return X

def near_block(D,start,K=12):
    D=D.copy();D[np.arange(len(D)),start+np.arange(len(D))]=np.inf
    near=np.argpartition(D,K-1,axis=1)[:,:K]
    vals=np.take_along_axis(D,near,axis=1)
    ix=np.lexsort((near,vals),axis=1);near=np.take_along_axis(near,ix,axis=1);vals=np.take_along_axis(vals,ix,axis=1)
    return dict(near=near,dlow=np.floor(np.ldexp(vals.astype(np.float64),24)).astype(np.int64),dhi=np.ceil(np.ldexp(vals.astype(np.float64),24)).astype(np.int64))
def fused(D,q,start):
    ls,rs,p,_=profile(D,q,start=start,keep_grid=False,exact=True)
    p.update(near_block(D,start))
    return ls,rs,p
def split(D,q,start,ls,rs):
    rows,n=D.shape;u=np.empty(rows,np.int64);l=u.copy();assert S.split_pointwise(D,rows,n,q,u,l)==0
    p=make_profile(D,ls,rs,start);p['u']=u;p['l']=l
    return p
def run(view):
    meta=json.load(open(f'aloi_fast_stream_{view}.json'));prior=json.load(open(f'analytic_pair06_{view}_q2.json'));base=json.load(open(f'pair_coupled06_{view}.json'))
    X=load_view(view);n,d=X.shape;assert n==40000 and hashlib.sha256(X.tobytes()).hexdigest()==meta['X_sha']
    c=ExactCityblock(X);assert c.proof==base['grid'];slack=base['triangle_slack_grid'];q=2
    ls,rs=bands(n);assert all(np.array_equal(a,b) for a,b in zip((ls,rs),specific_bands(n,q)))
    keys=['P','V','F','a','u','l','near','dlow','dhi'];P={k:[] for k in keys};hashes=[]
    # Freeze block positions from 0 to 624 in evenly spaced order, independent of results.
    chosen=set(np.linspace(0,n//64-1,32,dtype=int).tolist());samples=[]
    t_total=time.perf_counter();ts_dist=ts_hash=ts_new=ts_split=0.
    for z,start in enumerate(range(0,n,64)):
        t=time.perf_counter();D=c.block(start,64);D[np.arange(len(D)),start+np.arange(len(D))]=0
        ts_dist+=time.perf_counter()-t
        t=time.perf_counter();h=hashlib.sha256(D.tobytes()).hexdigest();assert h==meta['block_hashes'][z];hashes.append(h);ts_hash+=time.perf_counter()-t
        if z in chosen and len(samples)%2:
            t=time.perf_counter();old=split(D,q,start,ls,rs);elapsed_old=time.perf_counter()-t;ts_split+=elapsed_old
            t=time.perf_counter();l0,r0,p=fused(D,q,start);elapsed_new=time.perf_counter()-t
        else:
            t=time.perf_counter();l0,r0,p=fused(D,q,start);elapsed_new=time.perf_counter()-t
            if z in chosen:
                t=time.perf_counter();old=split(D,q,start,ls,rs);elapsed_old=time.perf_counter()-t;ts_split+=elapsed_old
        ts_new+=elapsed_new;assert np.array_equal(l0,ls) and np.array_equal(r0,rs)
        if z in chosen:
            for k in keys:assert np.array_equal(p[k],old[k]),(view,z,k)
            samples.append(dict(block=z,new=elapsed_new,split=elapsed_old,rows=len(D),source_hash=h))
        for k in keys:P[k].append(p[k])
        if z%64==0:print(view,'blocks',z+1,'of',n//64,'elapsed',round(time.perf_counter()-t_total,1),flush=True)
    p={k:np.concatenate(P[k],axis=0) for k in keys};del P
    assert len(hashes)==625 and int(p['u'].sum())==meta['old2_upper'] and int(p['l'].sum())==meta['old2_lower']
    t=time.perf_counter()
    I=np.repeat(np.arange(n),p['near'].shape[1]);J=p['near'].ravel();a=np.minimum(I,J);b=np.maximum(I,J);_,take=np.unique(a*n+b,return_index=True)
    E=np.ascontiguousarray(np.c_[a[take],b[take]],np.int64);dl=p['dlow'].ravel()[take];dh=p['dhi'].ravel()[take]
    assert len(E)==base['edges'];edge_hash=hashlib.sha256(E.tobytes()).hexdigest()
    out=coupled(n,ls,rs,p['P'],p['V'],p['F'],p['u'],p['a'],E,dl,dh,slack)
    w=np.empty(len(E),np.int64);assert L.greedy_fused(n,len(E),E,out,w)==0
    cap=np.zeros(n,np.int64);np.add.at(cap,E[:,0],w);np.add.at(cap,E[:,1],w);assert cap.max()<=2
    score0=int(np.dot(w,out[:,2]));assert score0==prior['greedy_loss_twice'];greedy_ub=int(p['u'].sum())-score0//2
    edge_sec=time.perf_counter()-t
    print(view,'full greedy exact',greedy_ub,'ratio sampled',sum(x['split'] for x in samples)/sum(x['new'] for x in samples),flush=True)
    t=time.perf_counter()
    pos=np.flatnonzero(out[:,2]>0);Epos=E[pos];cnt=len(pos)
    A=coo_matrix((np.ones(2*cnt),(Epos.T.reshape(-1),np.tile(np.arange(cnt),2))),shape=(n,cnt)).tocsc()
    fit=linprog(-out[pos,2].astype(float)/Q,A_ub=A,b_ub=np.ones(n),bounds=(0,1),method='highs',options={'time_limit':120.0})
    ww=np.zeros(len(E),np.int64);valid=False
    if fit.x is not None and np.all(np.isfinite(fit.x)):
        ww[pos]=np.clip(np.rint(fit.x*2),0,2).astype(np.int64);cc=np.zeros(n,np.int64)
        np.add.at(cc,E[:,0],ww);np.add.at(cc,E[:,1],ww);valid=np.all(cc<=2)
    score=int(np.dot(ww,out[:,2])) if valid else -1
    if score<score0:ww=w;score=score0
    upper=int(p['u'].sum())-score//2
    lp_sec=time.perf_counter()-t
    t=time.perf_counter();selected=np.flatnonzero(ww)
    for e in selected:
        i,j=map(int,E[e]);assert tuple(out[e])==pairpy(n,ls,rs,p,i,j,int(dl[e]),int(dh[e]),slack,p['u'])
    replay_sec=time.perf_counter()-t
    cc=np.zeros(n,np.int64);np.add.at(cc,E[:,0],ww);np.add.at(cc,E[:,1],ww);assert cc.max()<=2
    den=n*Q;ref=int(p['l'].sum());assert upper<ref
    info=dict(view=view,n=n,d=d,q=q,source_X_sha=meta['X_sha'],source_blocks=len(hashes),all_hashes_match=True,block_hashes=hashes,edges=len(E),edge_hash=edge_hash,
       prior_greedy_num=int(p['u'].sum())-prior['greedy_loss_twice']//2,new_greedy_num=greedy_ub,greedy_exact_match=True,prior_fractional_num=prior['upper_num'],new_fractional_num=upper,den=den,ref_lower_num=ref,strict_rel=(ref-upper)/ref,active_replays=len(selected),fractional_LP_status=int(fit.status),fractional_valid=bool(valid),max_capacity=int(cc.max()),
       sample_blocks=samples,sampled_speedup=sum(x['split'] for x in samples)/sum(x['new'] for x in samples),sampled_median_speedup=float(np.median([x['split']/x['new'] for x in samples])),
       distance_sec=ts_dist,source_hash_sec=ts_hash,fused_profile_neighbor_sec=ts_new,edge_and_greedy_sec=edge_sec,LP_sec=lp_sec,replay_sec=replay_sec,construction_accounted_sec=ts_dist+ts_hash+ts_new+edge_sec+lp_sec,extra_split_benchmark_sec=ts_split,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(f'fused12_large_{view}.json').write_text(json.dumps(info,indent=2));print('COMPLETE',{k:v for k,v in info.items() if k not in ['block_hashes','sample_blocks']},flush=True)
    # Lightweight active-edge witness (profile rows verified on repeat using public sources).
    np.savez_compressed(f'fused12_large_witness_{view}.npz',edges=E,weights=ww,out=out,u=p['u'],l=p['l'],dl=dl,dh=dh,ls=ls,rs=rs)
if __name__=='__main__':run(sys.argv[1])
