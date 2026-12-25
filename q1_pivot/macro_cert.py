"""Fixed-profile macro-ASW occupancy relaxation and exact rational dual replay."""
import numpy as np,sys,json,time
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial.distance import pdist,squareform
from silhouette_upper_bound import upper_bound_macro_silhouette
from largest_cert import prepare
from cross_mass_cert import Q
from original_protocol import load
def run(D,profile):
    n=len(D);k=len(profile);S,counts=np.unique(profile,return_counts=True);caps=S*counts
    assert caps.sum()==n
    st=time.perf_counter();baseline_error=None
    try:old=float(upper_bound_macro_silhouette(D,profile))
    except ZeroDivisionError as e:old=None;baseline_error=repr(e)
    oldsec=time.perf_counter()-st
    st=time.perf_counter();U,_,_,_=prepare(D);ncols=len(S)
    # macro contribution is s_i / cluster size. Upward rounding of U/s.
    W=-((-U[:,S-1])//S)
    p=np.arange(n*ncols);rr=np.r_[np.repeat(np.arange(n),ncols),n+np.tile(np.arange(ncols),n)]
    eq=coo_matrix((np.ones(2*len(p)),(rr,np.tile(p,2))),shape=(n+ncols,n*ncols)).tocsr()
    b=np.r_[np.ones(n),caps]
    lp=linprog(-W.ravel().astype(float)/Q,A_eq=eq,b_eq=b,bounds=(0,None),method='highs')
    if not lp.success:raise RuntimeError(lp.message)
    lam=np.rint(-lp.eqlin.marginals[n:]*Q).astype(np.int64)
    # exact feasible dual via explicit maxima; any lambda works.
    assert n*(max(abs(int(W.min())),abs(int(W.max())))+max(abs(int(lam.min())),abs(int(lam.max())))) < (1<<60)
    q=int((W-lam).max(1).sum(dtype=np.int64))+sum(int(v)*int(c) for v,c in zip(lam,caps))
    val=q/(Q*k)
    return dict(n=n,k=k,cluster_sizes=profile,distinct_sizes=S.tolist(),caps=caps.tolist(),author=old,baseline_error=baseline_error,numerical_assignment=float(-lp.fun/k),cert=val,cert_num=q,cert_den=Q*k,prices=lam.tolist(),secs=time.perf_counter()-st,author_secs=oldsec)
if __name__=='__main__':
    name=sys.argv[1];r=json.load(open('original_'+name+'.json'))
    if 'pamsil_sizes' not in r:raise SystemExit('PAMSIL profile unavailable')
    X,metric=load(name);D=squareform(pdist(X,metric=metric));p=run(D,r['pamsil_sizes'])
    if name=='ceramic':p['combined_cert']=min(p['cert'],json.load(open('ceramic_conflict_cert.json'))['ub_value'])
    else:p['combined_cert']=p['cert']
    json.dump(p,open('macro_cert_'+name+'.json','w'),indent=2);print(name,p,flush=True)
