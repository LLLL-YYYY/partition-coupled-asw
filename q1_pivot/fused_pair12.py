"""Fused exact-rational row max and band profiles for Phase06 analytic certificate.
Input binary64, finite symmetric dissimilarities, n>=4. No change to the candidate
graph, branch kernel, weight capacity or verification. Profile supports row blocks.
"""
from pathlib import Path
import ctypes as C
import numpy as np
import time
from pair_analytic06 import Q,coupled,pairpy
from small_analytic_panel06 import specific_bands

L=C.CDLL(str(Path('fused_pair12_lib.so').resolve()))
i64=np.ctypeslib.ndpointer(dtype=np.int64,flags='C_CONTIGUOUS')
f64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
PVOID=C.c_void_p
L.profile_fused.argtypes=[C.c_int]*6+[f64,i64,i64,PVOID]+[i64]*6
L.profile_fused.restype=C.c_int
L.edge_delta_fused.argtypes=[C.c_int,C.c_int,i64,i64,i64,i64];L.edge_delta_fused.restype=C.c_int
L.greedy_fused.argtypes=[C.c_int,C.c_int,i64,i64,i64];L.greedy_fused.restype=C.c_int

def profile(D,q,start=0,keep_grid=True,exact=False):
    D=np.ascontiguousarray(D,dtype=np.float64);rows,n=D.shape
    ls,rs=specific_bands(n,q);B=len(ls)
    assert B>0
    g=np.empty((rows,n),np.int64) if keep_grid else None
    p={k:np.empty((rows,B),np.int64) for k in ('P','V','F')}
    p.update({k:np.empty(rows,np.int64) for k in ('a','u','l')})
    code=L.profile_fused(rows,n,start,q,B,int(exact),D,ls,rs,g.ctypes.data if g is not None else None,p['P'],p['V'],p['F'],p['a'],p['u'],p['l'])
    if code:raise ValueError(f'profile_fused rejected input (guard {code})')
    return ls,rs,p,g

def graph(D,neighbors=12):
    D=D.copy();n=len(D);assert neighbors>=1;K=min(neighbors,n-1)
    D[np.arange(n),np.arange(n)]=np.inf
    near=np.argpartition(D,K-1,axis=1)[:,:K]
    I=np.repeat(np.arange(n),K);J=near.ravel()
    a=np.minimum(I,J);b=np.maximum(I,J);_,take=np.unique(a*n+b,return_index=True)
    return np.ascontiguousarray(np.c_[a[take],b[take]],np.int64)

def certificate(D,q,detail=False,replay=True,exact=False,neighbors=12):
    t0=time.perf_counter();n=len(D)
    assert D.dtype==np.float64 and np.isfinite(D).all() and np.all(D>=0) and np.array_equal(D,D.T) and not np.any(np.diag(D))
    assert n*n*max(1,float(D.max()))*2**24<2**60
    ls,rs,p,G=profile(D,q,exact=exact)
    t1=time.perf_counter()
    E=graph(D,neighbors);dl=np.empty(len(E),np.int64);dh=dl.copy()
    assert L.edge_delta_fused(n,len(E),G,E,dl,dh)==0
    t2=time.perf_counter();out=coupled(n,ls,rs,p['P'],p['V'],p['F'],p['u'],p['a'],E,dl,dh,0)
    w=np.empty(len(E),np.int64);assert L.greedy_fused(n,len(E),E,out,w)==0
    cap=np.zeros(n,np.int64);np.add.at(cap,E[:,0],w);np.add.at(cap,E[:,1],w);assert np.all(cap<=2) and np.all(w>=0)
    sel=np.flatnonzero(w);ub=int(p['u'].sum())-int(out[sel,2].sum())
    t3=time.perf_counter()
    if replay:
        for e in sel:
            i,j=map(int,E[e]);assert tuple(out[e])==pairpy(n,ls,rs,p,i,j,int(dl[e]),int(dh[e]),0,p['u'])
    t4=time.perf_counter()
    r=dict(reference_lower_num=int(p['l'].sum()),reference_upper_num=int(p['u'].sum()),upper_num=ub,edges=len(E),selected=len(sel),den=n*Q,seconds=t3-t0,profile_seconds=t1-t0,graph_delta_seconds=t2-t1,edge_pack_seconds=t3-t2,replay_seconds=t4-t3,total_with_replay=t4-t0)
    return (r,(ls,rs,p,E,dl,dh,out,w,G)) if detail else r
