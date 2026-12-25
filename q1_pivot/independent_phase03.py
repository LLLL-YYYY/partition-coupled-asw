"""Frozen independent validation, exact certificates and feasible lower bounds."""
import os,sys,json,time,hashlib,numpy as np,pandas as pd
from scipy.spatial.distance import pdist,squareform
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from silhouette_upper_bound import upper_bound_samples
from largest_cluster import run as prop
from largest_cert import certify
from cross_mass import run as cross
from cross_mass_cert import certify as cross_cert
def load(name):
 f='independent_data/'+name+'/'
 if name=='seeds': X=np.loadtxt(f+'seeds_dataset.txt')[:,:-1]
 elif name=='glass':X=pd.read_csv(f+'glass.data',header=None).iloc[:,1:-1].to_numpy()
 elif name=='ionosphere':X=pd.read_csv(f+'ionosphere.data',header=None).iloc[:,:-1].to_numpy()
 elif name=='libras':X=pd.read_csv(f+'movement_libras.data',header=None).iloc[:,:-1].to_numpy()
 elif name=='segment':X=np.loadtxt(f+'segment.dat')[:,:-1]
 elif name=='multiple':X=np.column_stack([np.loadtxt(f+'mfeat-'+s) for s in ('fou','fac','kar','pix','zer','mor')])
 else:raise ValueError(name)
 return StandardScaler().fit_transform(X)
def repair(D,z,k,q):
 z=z.copy();cnt=np.bincount(z,minlength=k);steps=0
 while cnt.min()<q:
  b=int(np.argmin(cnt));inds=np.flatnonzero(cnt[z]>q)
  if cnt[b]>0:to=D[np.ix_(inds,np.flatnonzero(z==b))].mean(1)
  else:to=np.zeros(len(inds))
  own=np.zeros(len(inds))
  for a in np.unique(z[inds]):
   u=np.flatnonzero(z[inds]==a);own[u]=D[np.ix_(inds[u],np.flatnonzero(z==a))].sum(1)/(cnt[a]-1)
  i=int(inds[int(np.argmin(to-own))]);a=z[i];cnt[a]-=1;cnt[b]+=1;z[i]=b;steps+=1
 assert cnt.min()>=q
 return z,steps
def candidates(D,X,k):
 r={}
 for seed in range(42,47):
  z=KMeans(n_clusters=k,n_init=1,random_state=seed).fit_predict(X)
  r['kmeans'+str(seed)]=z
 r['average_link']=AgglomerativeClustering(n_clusters=k,metric='precomputed',linkage='average').fit_predict(D)
 try:
  import kmedoids
  r['fastmsc']=np.asarray(kmedoids.fastmsc(D,k,random_state=42).labels)
 except Exception as e: print('fastmsc_fail',repr(e),flush=True)
 return r
def run(name):
 manifest=json.load(open('INDEPENDENT_SOURCE_MANIFEST.json'))[name]
 assert hashlib.sha256(open('independent_data/'+name+'.zip','rb').read()).hexdigest()==manifest['sha256']
 X=load(name);n,d=X.shape;k=manifest['k'];assert (n,d)==(manifest['n'],manifest['d']),(name,X.shape)
 D=squareform(pdist(X));starts=candidates(D,X,k)
 if k==2:
  cm=cross(D);cc=cross_cert(D,cm['rows'])
  zz=np.zeros(n,dtype=int);zz[cc['singleton_idx']]=1;starts['isolated']=zz
 out=dict(name=name,n=n,d=d,k=k,D_sha=hashlib.sha256(D.tobytes()).hexdigest(),source_zip_sha=manifest['sha256'],results=[])
 for q in sorted(set([1,max(1,n//(4*k))])):
  p=prop(D,ks=(k,),min_size=q)[0];c=certify(D,k,q,p)
  ub=c['ub_value']
  if k==2:ub=min(ub,max(a['cert'] for a in cc['rows'] if a['m']>=q)/cc['den'])
  old=float(upper_bound_samples(D,m=q).mean());fo=[]
  for label,z in starts.items():
   zz,steps=repair(D,z,k,q);s=float(silhouette_score(D,zz,metric='precomputed'));fo.append(dict(method=label,ASW=s,min_size=int(np.bincount(zz).min()),repair_steps=steps))
  lb=max(x['ASW'] for x in fo)
  assert lb<=ub+1e-5,(name,q,lb,ub)
  out['results'].append(dict(q=q,old=old,legal=p['old'],dual=p['dual'],largest_cap=p['largest_cap'],cross=p['largest_cross'],cert=ub,lb=lb,candidates=fo,full_cert=c))
  json.dump(out,open('independent_'+name+'.json','w'),indent=2);print(name,q,'old',old,'cert',ub,'lb',lb,flush=True)
if __name__=='__main__':run(sys.argv[1])
