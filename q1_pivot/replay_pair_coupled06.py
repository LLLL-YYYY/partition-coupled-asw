"""Independent profile/edge replay from original source rows, plus prior exact pair ablation.
64 fixed sample edges from final matching, no outcome filtering. Every source block rebuilt
and checked against prior 625 hashes. Every selected edge integer-replayed in main program.
"""
import json,numpy as np,sys,hashlib,time,math
from scipy.spatial.distance import cdist
from pair_coupled06 import Q
from exact_cityblock05 import ExactCityblock
from sparse_pair40k05 import exact_pair
from collections import OrderedDict
def run(view):
    root='aloi_blocks_'+view;X=np.load(root+'/X.npy');n=len(X);m=json.load(open(f'aloi_fast_stream_{view}.json'));z=np.load(f'pair_coupled06_{view}_witness.npz');r=json.load(open(f'pair_coupled06_{view}.json'))
    assert hashlib.sha256(X.tobytes()).hexdigest()==m['X_sha']
    e=z['edges'];s=z['select'];out=z['out'];u=z['u'];ls=z['ls'];rs=z['rs'];P=z['P'];V=z['V'];F=z['F'];amin=z['a'];dl=z['dl'];dh=z['dh'];slack=r['triangle_slack_grid']
    assert len(np.unique(e[s].ravel()))==len(s)*2 and int(out[s,2].sum())==r['loss'] and int(u.sum())==m['old2_upper']
    rng=np.random.default_rng(20260625);take=rng.choice(s,size=min(64,len(s)),replace=False);c=ExactCityblock(X);assert c.proof==r['grid']
    cache=OrderedDict();hashes={};rows=set();stats=[];st=time.perf_counter()
    def get(i):
      k=(int(i)//64)*64
      if k not in cache:
        # independent scipy reduction for original full row block, not SIMD kernel used in production
        D=cdist(X[k:k+64],X,metric='cityblock').astype(np.float32);D[np.arange(len(D)),k+np.arange(len(D))]=0
        h=hashlib.sha256(D.tobytes()).hexdigest();assert h==m['block_hashes'][k//64];hashes[k]=h
        if len(cache)>=8:cache.popitem(last=False)
        cache[k]=D
      else:cache.move_to_end(k)
      return cache[k][i-k].copy()
    def verify(i,d):
      # Different implementation: separately sort integer floor/ceil of explicitly deleted self.
      a=np.delete(d,i).astype(np.float64)
      l=np.sort(np.floor(np.ldexp(a,24)).astype(np.int64));h=np.sort(np.ceil(np.ldexp(a,24)).astype(np.int64))
      lp=np.r_[0,np.cumsum(l)];hp=np.r_[0,np.cumsum(h)]
      assert np.array_equal(lp[ls],P[i]) and np.array_equal(l[ls-1],V[i])
      assert np.array_equal(hp[-1]-hp[rs],F[i]) and l[0]==amin[i]
      rows.add(int(i))
    for x in take:
        i,j=map(int,e[x]);a,b=get(i),get(j);verify(i,a);verify(j,b)
        la=np.floor(np.ldexp(a.astype(np.float64),24)).astype(np.int64);ha=np.ceil(np.ldexp(a.astype(np.float64),24)).astype(np.int64)
        lb=np.floor(np.ldexp(b.astype(np.float64),24)).astype(np.int64);hb=np.ceil(np.ldexp(b.astype(np.float64),24)).astype(np.int64)
        assert la[j]==dl[x] and ha[j]==dh[x] and lb[i]==dl[x] and hb[i]==dh[x]
        delta=max(int((ha-lb).max()),int((hb-la).max()));assert delta<=int(dh[x])+slack
        old=exact_pair(a,b,i,j,2);assert old[:2]==[int(u[i]),int(u[j])]
        stats.append(dict(i=i,j=j,edge=int(x),old_loss=int(old[-1]),new_loss=int(out[x,2]),old_same=int(old[2]),old_different=int(old[3]),new_same=int(out[x,0]),new_different=int(out[x,1]),delta=delta))
    loss0=sum(x['old_loss'] for x in stats);loss1=sum(x['new_loss'] for x in stats)
    o=dict(view=view,sample_seed=20260625,source_blocks=len(hashes),profile_rows=len(rows),bands_checked=len(rows)*len(ls),selected_all_aggregate=True,sample_pairs=len(stats),new_wins=sum(x['new_loss']>x['old_loss'] for x in stats),ties=sum(x['new_loss']==x['old_loss'] for x in stats),losses=sum(x['new_loss']<x['old_loss'] for x in stats),prior_mean_loss=loss0/(len(stats)*Q),new_mean_loss=loss1/(len(stats)*Q),stats=stats,verified_hashes=hashes,seconds=time.perf_counter()-st)
    json.dump(o,open(f'replay_pair_coupled06_{view}.json','w'),indent=2);print({k:v for k,v in o.items() if k not in ('stats','verified_hashes')},flush=True)
if __name__=='__main__':run(sys.argv[1])
