import numpy as np,json,time,sys,hashlib
from scipy.spatial.distance import pdist,squareform
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.metrics import silhouette_score
from silhouette_upper_bound import upper_bound_samples
import largest_cluster as LC,largest_cert as CC
from original_protocol import load
from independent_phase03 import repair
def run(name):
 X,metric=load(name);D=squareform(pdist(X,metric=metric));n=len(D);oldref=json.load(open('original_'+name+'.json'));h=hashlib.sha256(D.tobytes()).hexdigest();assert h==oldref['D_sha']
 # warm numba author implementation; cache only candidate internal reusable arrays
 upper_bound_samples(D,m=1)
 st=time.perf_counter();a=LC.setup(D);b=CC.prepare(D);pre_sec=time.perf_counter()-st
 # unchanged math; frozen source functions take identical prepared arrays.
 LC.setup=lambda _:a;CC.prepare=lambda _:b
 # lower candidates in actual metric, KMeans warm starting when metric not Euclidean only heuristic.
 ag=AgglomerativeClustering(n_clusters=None,distance_threshold=0,metric='precomputed',linkage='average',compute_full_tree=True).fit(D)
 # direct fit by k easiest, equivalent.
 out=dict(name=name,n=n,D_sha=h,preparation_sec=pre_sec,results=[])
 for k in range(2,16):
  lower={}
  z=KMeans(n_clusters=k,n_init=1,random_state=42).fit_predict(X);lower['kmeans']=z
  lower['average_link']=AgglomerativeClustering(n_clusters=k,metric='precomputed',linkage='average').fit_predict(D)
  try:
   import kmedoids
   lower['fastmsc']=np.asarray(kmedoids.fastmsc(D,k,random_state=42).labels)
  except Exception as e: print('fastmsc_fail',name,k,repr(e),flush=True)
  for q in sorted(set([1,max(1,n//(4*k))])):
   tt=time.perf_counter();author=float(upper_bound_samples(D,m=q).mean());at=time.perf_counter()-tt
   tt=time.perf_counter();p=LC.run(D,ks=(k,),min_size=q)[0];cert=CC.certify(D,k,q,p);ct=time.perf_counter()-tt
   lbs=[]
   for m,z in lower.items():
    zz,step=repair(D,z,k,q);lbs.append(dict(method=m,value=float(silhouette_score(D,zz,metric='precomputed')),steps=step))
   lb=max(x['value'] for x in lbs)
   assert lb<=cert['ub_value']+1e-5,(name,k,q,lb,cert['ub_value'])
   r=dict(k=k,q=q,author=author,legal=p['old'],count_dual=p['dual'],cap=p['largest_cap'],cross=p['largest_cross'],cert=cert['ub_value'],lb=lb,lower_methods=lbs,author_sec=at,ours_cached_sec=ct,full_cert=cert)
   out['results'].append(r);json.dump(out,open('sweep_'+name+'.json','w'),separators=(',',':'));print(name,k,q,author,cert['ub_value'],lb,flush=True)
if __name__=='__main__':run(sys.argv[1])
