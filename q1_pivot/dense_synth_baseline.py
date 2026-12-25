import numpy as np,json,time,sys,hashlib,resource
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs
from silhouette_upper_bound import upper_bound_samples
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
spec=[(400,64,5,6),(400,64,2,2),(400,128,7,3),(1000,300,5,2),(10000,32,20,2),(10000,1024,20,4)]
idx=int(sys.argv[1]);n,d,k,s=spec[idx];X,y=make_blobs(n_samples=n,n_features=d,centers=k,cluster_std=s,random_state=0)
upper_bound_samples(np.array([[0.,1.,2.,3.],[1.,0.,1.,2.],[2.,1.,0.,1.],[3.,2.,1.,0.]]))
st=time.perf_counter();D=cdist(X,X);dist=time.perf_counter()-st
st=time.perf_counter();b=float(upper_bound_samples(D).mean());bs=time.perf_counter()-st
# feasible KMeans and formula evaluation on exact same matrix.
z=KMeans(n_clusters=k,n_init=1,random_state=42).fit_predict(X);lb=float(silhouette_score(D,z,metric='precomputed'))
out=dict(n=n,d=d,k=k,std=s,author_ub=b,feasible=lb,dist_sec=dist,bound_sec=bs,total_sec=dist+bs,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,D_sha=hashlib.sha256(memoryview(D)).hexdigest())
json.dump(out,open('dense_synth_'+str(idx)+'.json','w'),indent=2);print(out,flush=True)
