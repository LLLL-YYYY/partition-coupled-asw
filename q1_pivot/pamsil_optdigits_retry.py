import time,json,hashlib,numpy as np,kmedoids
from original_protocol import load,ref
from scipy.spatial.distance import squareform,pdist
from sklearn.metrics import silhouette_score
X,metric=load('optdigits');D=squareform(pdist(X,metric=metric));r=json.load(open('original_optdigits.json'));assert hashlib.sha256(D.tobytes()).hexdigest()==r['D_sha']
st=time.perf_counter();p=kmedoids.pamsil(diss=D,medoids=10,random_state=42);z=p.labels;v=float(silhouette_score(D,z,metric='precomputed'));counts=np.bincount(z)
out=dict(k=10,asw=v,sizes=counts.tolist(),secs=time.perf_counter()-st,seed=42,cap=300)
json.dump(out,open('optdigits_pamsil_retry.json','w'),indent=2);print(out,flush=True)
