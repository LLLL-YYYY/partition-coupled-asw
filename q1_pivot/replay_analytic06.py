"""Independent source-row and exact weighted certificate audit for analytic extension."""
import json,sys,hashlib,time
import numpy as np
from scipy.spatial.distance import cdist
from pair_analytic06 import pairpy,Q
def run(view):
    X=np.load(f'aloi_blocks_{view}/X.npy');n=len(X);m=json.load(open(f'aloi_fast_stream_{view}.json'));base=json.load(open(f'pair_coupled06_{view}.json'));assert hashlib.sha256(X.tobytes()).hexdigest()==m['X_sha']
    z=np.load(f'pair_coupled06_{view}_witness.npz');E=z['edges'];dl=z['dl'];dh=z['dh'];ls=z['ls'];rs=z['rs'];p={k:z[k] for k in ('P','V','F','a')};s=base['triangle_slack_grid'];rows=[];st=time.perf_counter()
    for q in (1,2):
      f=np.load(f'analytic_pair06_{view}_q{q}.npz');a=json.load(open(f'analytic_pair06_{view}_q{q}.json'));w=f['weights'];out=f['out'];u=f['u'];select=np.flatnonzero(w)
      caps=np.zeros(n,np.int64);np.add.at(caps,E[:,0],w);np.add.at(caps,E[:,1],w);assert np.all(caps<=2) and np.all(w>=0)
      exact_loss=sum(int(w[e])*int(out[e,2]) for e in select);assert exact_loss==a['weighted_loss_twice'] and int(u.sum())-exact_loss//2==a['upper_num']
      rng=np.random.default_rng(6202600+q);sample=rng.choice(select,64,replace=False)
      seen=set()
      for e in sample:
        i,j=map(int,E[e]);D=cdist(X[[i,j]],X,metric='cityblock').astype(np.float32);D[0,i]=D[1,j]=0
        l=np.floor(np.ldexp(D.astype(np.float64),24)).astype(np.int64);h=np.ceil(np.ldexp(D.astype(np.float64),24)).astype(np.int64)
        assert l[0,j]==l[1,i]==dl[e] and h[0,j]==h[1,i]==dh[e]
        assert max(int((h[0]-l[1]).max()),int((h[1]-l[0]).max()))<=int(dh[e])+s
        for t,k in enumerate((i,j)):
            L=np.sort(np.delete(l[t],k));H=np.sort(np.delete(h[t],k));pl=np.r_[0,np.cumsum(L)];ph=np.r_[0,np.cumsum(H)]
            assert np.array_equal(pl[ls],p['P'][k]) and np.array_equal(L[ls-1],p['V'][k])
            assert np.array_equal(ph[-1]-ph[rs],p['F'][k]) and L[0]==p['a'][k];seen.add(k)
        assert tuple(out[e])==pairpy(n,f['ls'],f['rs'],p,i,j,int(dl[e]),int(dh[e]),s,u)
      rows.append(dict(q=q,source_rows=len(seen),sample_edges=len(sample),bands_checked=len(seen)*len(ls),active_edges=len(select),integer_weight_aggregate=exact_loss,upper_num=a['upper_num'],all_valid=True))
    o=dict(view=view,rows=rows,seconds=time.perf_counter()-st);json.dump(o,open(f'replay_analytic06_{view}.json','w'),indent=2);print(o,flush=True)
if __name__=='__main__':run(sys.argv[1])
