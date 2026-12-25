"""Original published UB_m feasible space: ANY admissible number of clusters,
same min q and exact same dissimilarity matrix, no k restriction.
We enumerate all k=2..floor(n/q), take MAX of strict fixed-k upper bounds,
and may intersect with independent unrestricted size-pair upper.
"""
import numpy as np,json,time,sys,hashlib
from scipy.spatial.distance import pdist,squareform
from original_protocol import load,ref
import largest_cluster as LC, largest_cert as CC
from size_pair_cert import run as pair
def main(name):
 X,metric=load(name);D=squareform(pdist(X,metric=metric));n=len(D);k,q,*_=ref[name];base=json.load(open('original_'+name+'.json'));h=hashlib.sha256(D.tobytes()).hexdigest();assert h==base['D_sha']
 t=time.perf_counter()
 p=pair(D,q,0);json.dump(p,open('size_pair_'+name+'_minq_unrestricted.json','w'),indent=2)
 a=LC.setup(D);b=CC.prepare(D);LC.setup=lambda _:a;CC.prepare=lambda _:b
 rows=[];out=dict(name=name,n=n,q=q,D_sha=h,original_UBm=base['author_ubm'],unrestricted_pair=p['upper_value'],rows=rows)
 for k0 in range(2,n//q+1):
  p0=LC.run(D,ks=(k0,),min_size=q)[0];r=CC.certify(D,k0,q,p0)
  rows.append(r);json.dump(out,open('unrestricted_q_'+name+'.json','w'),separators=(',',':'));print(name,q,k0,r['ub_value'],flush=True)
 assert [r['k'] for r in rows]==list(range(2,n//q+1))
 out['enumerated_ub']=max(r['ub_value'] for r in rows);out['final_ub']=min(out['enumerated_ub'],out['unrestricted_pair']);out['max_k']=max(rows,key=lambda x:x['ub'])['k'];out['secs']=time.perf_counter()-t
 json.dump(out,open('unrestricted_q_'+name+'.json','w'),separators=(',',':'));print('FINAL',name,{k:v for k,v in out.items() if k!='rows'},flush=True)
if __name__=='__main__':main(sys.argv[1])
