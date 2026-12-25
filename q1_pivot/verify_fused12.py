"""Parity, exact-oracle and fresh timing of the fused row/graph implementation.
All 28 pre-existing same-D configurations; no tuning on scores. Both old and fused
build both reference enclosures and pair bound; full replay outside timed construction.
"""
import numpy as np,json,hashlib,time,platform
from pathlib import Path
from scipy.spatial.distance import pdist,squareform
from silhouette_upper_bound import upper_bound
from verify_runtime08 import certificate as old
from fused_pair12 import certificate as new
from small_analytic_panel06 import orig,ind,specific_bands
from pair_analytic06 import make_profile,coupled,pairpy,Q
from fractional_pair06 import greedy
from cross_mass_cert import ratio_grid
from audit_whole_certificate08 import oracle

def compare_profiles(D,q,res,detail):
    ls,rs,p,E,dl,dh,out,w,G=detail;n=len(D)
    lo=np.floor(np.ldexp(D,24)).astype(np.int64);hi=np.ceil(np.ldexp(D,24)).astype(np.int64)
    assert np.array_equal(G>>1,lo) and np.array_equal((G>>1)+(G&1),hi)
    sl=np.sort(lo,axis=1);sh=np.sort(hi,axis=1);pl=np.cumsum(sl,axis=1);ph=np.cumsum(sh,axis=1);th=ph[:,-1];tl=pl[:,-1]
    t=np.arange(max(1,q-1),n-q,dtype=np.int64)
    a=pl[:,t]*(n-1-t);b=(th[:,None]-ph[:,t])*t
    U=ratio_grid(b-a,np.maximum(a,b),True)
    a=ph[:,t]*(n-1-t);b=(tl[:,None]-pl[:,t])*t
    L=ratio_grid(b-a,np.maximum(a,b),False)
    u=U.max(1);l=L.max(1)
    if q==1:u=np.maximum(0,u);l=np.maximum(0,l)
    assert np.array_equal(u,p['u']) and np.array_equal(l,p['l'])
    pp=make_profile(D,ls,rs,0,min(12,n-1));pp['a']=pl[:,ls[0]]//ls[0]
    for k in ['P','V','F','a']:assert np.array_equal(p[k],pp[k]),k
    I=np.repeat(np.arange(n),pp['near'].shape[1]);J=pp['near'].ravel();a=np.minimum(I,J);b=np.maximum(I,J);_,take=np.unique(a*n+b,return_index=True)
    e=np.c_[a[take],b[take]];assert np.array_equal(e,E)
    ddl=lo[e[:,0],e[:,1]];ddh=np.empty(len(e),np.int64)
    for k in range(0,len(e),256):
        i,j=e[k:k+256].T;ddh[k:k+len(i)]=np.maximum((hi[i]-lo[j]).max(1),(hi[j]-lo[i]).max(1))
    assert np.array_equal(ddl,dl) and np.array_equal(ddh,dh)
    o=coupled(n,ls,rs,pp['P'],pp['V'],pp['F'],u,pp['a'],e,ddl,ddh,0)
    assert np.array_equal(o,out) and np.array_equal(greedy(n,e,o),w)
    return n,len(e),n*len(ls)

def stress():
    rng=np.random.default_rng(20261225);rows=[]
    for n in range(4,9):
      for j in range(14):
        mode=j%7
        if mode==0:
            X=rng.integers(-5,6,(n,3));D=np.abs(X[:,None,:]-X[None,:,:]).sum(2).astype(float)
        else:
            A=rng.integers(0,20,(n,n));D=np.triu(A,1).astype(float);D+=D.T
            if mode==2:D=(D%3).astype(float)
            if mode==3:D[0]=D[:,0]=0
            if mode==4:D[:]=0
            if mode==5:D*=2.**-35
            if mode==6:
                T=np.triu(rng.integers(0,2,(n,n)),1);T+=T.T;D[T==1]*=2.**-25
        opt,cnt=oracle(D)
        from fractions import Fraction
        for q,o in opt.items():
            res,detail=new(D,q,True);nr,ne,nb=compare_profiles(D,q,res,detail)
            assert o<=Fraction(res['upper_num'],res['den'])<=Fraction(res['reference_upper_num'],res['den'])
            rows.append(dict(n=n,case=j,q=q,mode=mode,partitions=cnt[q],opt=str(o),row_checks=nr,edge_checks=ne,band_checks=nb,upper_num=res['upper_num'],den=res['den']))
    # Extra synthetic parity on all min sizes, (non-)metric ties, near grid boundaries.
    for n in [9,12,19,31,64]:
        for rep in range(5):
            A=rng.choice(np.array([0.,1e-13,2**-24,np.nextafter(2**-24,0),np.nextafter(2**-24,np.inf),.1,1.,3.,100.]),(n,n));D=np.triu(A,1);D+=D.T
            for q in [1,2,n//2]:
                res,detail=new(D,q,True);nr,ne,nb=compare_profiles(D,q,res,detail)
                rows.append(dict(n=n,case=rep,q=q,mode='boundary',partitions=0,row_checks=nr,edge_checks=ne,band_checks=nb,upper_num=res['upper_num'],den=res['den']))
    info=dict(configs=len(rows),whole_oracle_configs=sum(r['partitions']>0 for r in rows),partitions=sum(r['partitions'] for r in rows),rows=sum(r['row_checks'] for r in rows),edges=sum(r['edge_checks'] for r in rows),bands=sum(r['band_checks'] for r in rows),violations=0,records=rows)
    Path('fused12_stress.json').write_text(json.dumps(info,indent=2));print('STRESS', {k:v for k,v in info.items() if k!='records'},flush=True)

def bench():
    prior=json.load(open('small_analytic_panel06.json'));originals=set('ceramic wine wdbc customers heart dermatology rna optdigits'.split())
    W=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:]).astype(float)
    for fn in [old,new]:fn(W,1);fn(W,2)
    upper_bound(W,m=1);upper_bound(W,m=2)
    results=[]
    for name in dict.fromkeys(r['name'] for r in prior):
        if name in originals:X,metric=orig(name)
        else:X,metric=ind(name),'euclidean'
        D=squareform(pdist(X,metric=metric));sha=hashlib.sha256(D.tobytes()).hexdigest()
        for r in (r for r in prior if r['name']==name):
            q=r['q'];assert sha==r['D_sha']
            z,detail=new(D,q,True);compare_profiles(D,q,z,detail)
            # Time three arms in rotated order, with no disk I/O; both exact methods
            # include their independent replay separately (not in construct times).
            runs=[]
            for j in range(3):
                arm=['reference','old','new'];arm=arm[j:]+arm[:j]
                t={}
                for k in arm:
                    if k=='reference':
                        start=time.perf_counter();val=float(upper_bound(D,m=q));t[k]=dict(seconds=time.perf_counter()-start,value=val)
                    else:t[k]=(old if k=='old' else new)(D,q)
                for k in ['old','new']:
                    for key in ['reference_lower_num','reference_upper_num','upper_num','selected','edges','den']:assert t[k][key]==r[key],(name,q,k,key,t[k][key],r[key])
                assert r['reference_lower']-1e-12<=t['reference']['value']<=r['reference_upper_num']/r['den']+1e-12
                runs.append(t)
            result=dict(name=name,n=len(D),q=q,D_sha=sha,upper_num=r['upper_num'],ref_lower=r['reference_lower'],den=r['den'],selected=r['selected'],edges=r['edges'],strict=r['strict'],runs=runs)
            for k in ['reference','old','new']:result[k+'_median']=float(np.median([t[k]['seconds'] for t in runs]))
            result['old_over_new']=result['old_median']/result['new_median'];result['new_over_reference']=result['new_median']/result['reference_median']
            results.append(result)
            print(name,q,'old/new',round(result['old_over_new'],2),'new/SD',round(result['new_over_reference'],2),'s',round(result['new_median'],4),flush=True)
            Path('fused12_bench.json').write_text(json.dumps(dict(platform=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0].strip(': \t'),author_commit='4cf229ca92e1bbe72b14ee00043f57b468afb1fc',records=results),indent=2))
    print('COMPLETE',len(results),flush=True)
if __name__=='__main__':
    import sys
    (stress if sys.argv[1]=='stress' else bench)()
