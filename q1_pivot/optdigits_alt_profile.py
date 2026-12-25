import json,time,numpy as np,kmedoids
from original_protocol import load
from scipy.spatial.distance import cdist,squareform,pdist
from sklearn.metrics import silhouette_score,silhouette_samples
from macro_cert import run
X,metric=load('optdigits');D=squareform(pdist(X,metric=metric));st=time.perf_counter()
z=np.asarray(kmedoids.fastmsc(D,10,random_state=42).labels);sizes=np.bincount(z).tolist();asw=float(silhouette_score(D,z,metric='precomputed'))
s=silhouette_samples(D,z,metric='precomputed');macro=float(np.mean([s[z==i].mean() for i in range(10)]))
r=run(D,sizes);r.update(profile_method='FastMSC seed42 (NOT author PAMSIL)',feasible_ASW=asw,feasible_macro=macro,min_cluster_size=min(sizes),secs_total=time.perf_counter()-st)
json.dump(r,open('optdigits_alt_profile.json','w'),indent=2);print(r)
