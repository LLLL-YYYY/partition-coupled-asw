import json,sys,math,time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from pair_analytic06 import *
def greedy(n,edges,out):
    order=np.lexsort((edges[:,1],edges[:,0],-out[:,2]));used=set();w=np.zeros(len(edges),np.int64)
    for e in order:
        i,j=map(int,edges[e])
        if out[e,2]<=0:break
        if i in used or j in used:continue
        used.update((i,j));w[e]=2
    return w
def run(view,q):
    z=np.load(f'pair_coupled06_{view}_witness.npz');base=json.load(open(f'pair_coupled06_{view}.json'))
    m=json.load(open(f'aloi_fast_stream_{view}.json'));n=base['n'];edges=z['edges'];dl=z['dl'];dh=z['dh'];ls=z['ls'];rs=z['rs'].copy();p={k:z[k] for k in ('P','V','F','a')};slack=base['triangle_slack_grid']
    if q==1:
        rs[-1]=n-2
        # F last still upper bounds largest 1 via old 2-largest sum.
        u=np.concatenate([np.load(t)['tot'][:,0] for t in sorted(Path('aloi_blocks_'+view).glob('block_*.npz'))])
        assert int(u.sum())==m['old1_upper']
        out=coupled(n,ls,rs,p['P'],p['V'],p['F'],u,p['a'],edges,dl,dh,slack)
    else:
        u=z['u'];assert int(u.sum())==m['old2_upper'];out=coupled(n,ls,rs,p['P'],p['V'],p['F'],u,p['a'],edges,dl,dh,slack)
    prior=np.load(f'fractional_pair06_{view}_q{q}.npz')['out'];assert np.array_equal(out[:,0],prior[:,0]);assert np.all(out[:,1]<=prior[:,1]) and np.all(out[:,2]>=prior[:,2]);
    w0=greedy(n,edges,out);pos=np.flatnonzero(out[:,2]>0)
    e=edges[pos];cnt=len(e)
    A=coo_matrix((np.ones(2*cnt), (e.T.reshape(-1),np.tile(np.arange(cnt),2))),shape=(n,cnt)).tocsc()
    t=time.perf_counter()
    try:
      r=linprog(-out[pos,2].astype(float)/Q,A_ub=A,b_ub=np.ones(n),bounds=(0,1),method='highs',options={'time_limit':120.0})
      stat=int(r.status);msg=str(r.message)
    except Exception as ex:
      r=None;stat=-1;msg=repr(ex)
    w=np.zeros(len(edges),np.int64);valid=False
    if r is not None and r.x is not None and np.all(np.isfinite(r.x)):
        # exact validation, not trusting LP feasibility
        w[pos]=np.clip(np.rint(r.x*2),0,2).astype(np.int64)
        cap=np.zeros(n,np.int64);np.add.at(cap,edges[:,0],w);np.add.at(cap,edges[:,1],w)
        valid=bool(np.all(cap<=2))
    score0=int(np.dot(w0,out[:,2]));score=int(np.dot(w,out[:,2])) if valid else -1
    if score<score0:w=w0;score=score0;kept='greedy'
    else:kept='LP-half'
    cap=np.zeros(n,np.int64);np.add.at(cap,edges[:,0],w);np.add.at(cap,edges[:,1],w);assert cap.max()<=2 and w.min()>=0
    sel=np.flatnonzero(w)
    # all retained active edges arbitrary-integer replay
    for j in sel:
        i,k=map(int,edges[j]);assert tuple(out[j])==pairpy(n,ls,rs,p,i,k,int(dl[j]),int(dh[j]),slack,u)
    loss=score//2;ub=int(u.sum())-loss;old=m[f'old{q}_lower']
    info=dict(view=view,q=q,k=None,n=n,old_lower=old/(n*Q),greedy=(int(u.sum())-score0//2)/(n*Q),fractional=ub/(n*Q),strict_abs=(old-ub)/(n*Q),strict_rel=(old-ub)/old,old_upper_num=int(u.sum()),upper_num=ub,den=n*Q,weighted_loss_twice=score,greedy_loss_twice=score0,positive=cnt,active=len(sel),half_edges=int((w==1).sum()),full_edges=int((w==2).sum()),vertices=int((cap>0).sum()),LP_status=stat,LP_message=msg,LP_proposal_valid=valid,retained=kept,exact_python_replay=len(sel),seconds=time.perf_counter()-t)
    np.savez_compressed(f'analytic_pair06_{view}_q{q}.npz',weights=w,ls=ls,rs=rs,u=u,out=out)
    json.dump(info,open(f'analytic_pair06_{view}_q{q}.json','w'),indent=2);print(info,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
