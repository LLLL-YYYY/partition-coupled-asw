"""Exact published notebook sampling and fair comparisons for both ALOI views."""
import pandas as pd,numpy as np,json,hashlib,time,sys,gc
from pathlib import Path
from scipy.spatial.distance import pdist,squareform
from sklearn.metrics import silhouette_score,adjusted_rand_score,adjusted_mutual_info_score
from silhouette_upper_bound import upper_bound_samples
import kmedoids,largest_cluster as LC,largest_cert as CC
from size_pair_cert import run as pair
from strict_dominance04 import lower,integer_lower,Q
from replay_all import prepare
from replay_independent_phase03 import one
from fractions import Fraction as F

def load(view):
 f=f'aloi_data/aloi-hsb-{view}.csv.gz';expected={'5x5x5':'98953f57eb731c213f948ce74294deae','14x6x6':'5f0cb23aed035a9292706e54e3ab31d2'}[view]
 assert hashlib.md5(Path(f).read_bytes()).hexdigest()==expected
 df=pd.read_csv(f,sep=r'\s+',header=None,engine='python')
 df['class']=df.iloc[:,-1].str.extract(r'(\d+)',expand=False)
 df=df[df['class'].notna()];df['class']=df['class'].astype(int)
 return df

def replay_largest(D,U,C,P,TH,r):
 # Stored aggregate may also use an independently chosen global prices not
 # present in record. Replay the full largest-profile max as sufficient bound.
 rr=dict(r);rr['ub']=max(x['bound'] for x in r['rows']);v=one(D,U,C,P,TH,rr)
 v['production_ub']=r['ub'];v['profile_only']=v['ub']!=r['ub']
 return v
def certs(view):
 df=load(view);df=df.groupby('class',group_keys=False).apply(lambda g:g.sample(n=100,random_state=42)).reset_index(drop=True)
 n_features=125 if view=='5x5x5' else 504
 for classes,seed in [(2,872),(5,25)]:
  np.random.seed(seed);chosen=np.random.choice(df['class'].unique(),size=classes,replace=False)
  sub=df[df['class'].isin(chosen)];X=sub.iloc[:,:n_features].to_numpy();y=sub['class'].to_numpy();D=squareform(pdist(X,metric='cityblock'));n=len(D)
  h=hashlib.sha256(D.tobytes()).hexdigest();assert n==classes*100
  out=dict(view=view,n=n,d=n_features,seed=seed,classes=sorted(chosen.tolist()),D_sha=h,labels_sha=hashlib.sha256(y.tobytes()).hexdigest(),author_ub=float(upper_bound_samples(D).mean()),rows=[],q_bounds={})
  arr=lower(D);U,C,P,TH,*_=prepare(D)
  prep1=LC.setup(D);prep2=CC.prepare(D);old1=LC.setup;old2=CC.prepare;LC.setup=lambda _:prep1;CC.prepare=lambda _:prep2
  try:
   for method in ('pamsil','fastmsc','dynmsc'):
    t=time.perf_counter();model=getattr(kmedoids,method)(diss=D,medoids=10 if method=='dynmsc' else classes,random_state=42);z=np.asarray(model.labels)
    q=int(np.unique(z,return_counts=True)[1].min());k=int(len(np.unique(z)));sc=float(silhouette_score(D,z,metric='precomputed'))
    r=dict(method=method,asw=sc,k=k,q=q,ari=float(adjusted_rand_score(y,z)),ami=float(adjusted_mutual_info_score(y,z)),seconds=time.perf_counter()-t,labels=z.tolist(),author_ubm=float(upper_bound_samples(D,m=q).mean()))
    full=CC.certify(D,k,q,LC.run(D,ks=(k,),min_size=q)[0]);replay=replay_largest(D,U,C,P,TH,full);r['fixed_cert']=full;r['fixed_replay']=replay;r['fixed_reference_lower']=integer_lower(arr,q,n-(k-1)*q)
    assert replay['ub']<=r['fixed_reference_lower']
    for q0 in {1,q}:
     if str(q0) in out['q_bounds']:continue
     p=pair(D,q0,0);b=integer_lower(arr,q0,n-q0);z0=dict(pair=p,reference_lower=b,union=None,final_ub=p['upper'])
     if q0>1:
      rows=[];rs=[]
      for kk in range(2,n//q0+1):
       f=CC.certify(D,kk,q0,LC.run(D,ks=(kk,),min_size=q0)[0]);rs.append(replay_largest(D,U,C,P,TH,f));rows.append(f)
      assert [v['k'] for v in rows]==list(range(2,n//q0+1))
      z0.update(union=rows,replays=rs,final_ub=min(p['upper'],max(x['ub']for x in rs)))
     out['q_bounds'][str(q0)]=z0
    out['rows'].append(r)
    json.dump(out,open(f'aloi_{view}_{classes}.json','w'),indent=2)
    print(view,classes,method,q,sc,r['author_ubm'],replay['ub']/full['den'],out['q_bounds'][str(q)]['final_ub']/(n*Q),out['q_bounds']['1']['final_ub']/(n*Q),flush=True)
  finally:LC.setup=old1;CC.prepare=old2

if __name__=='__main__':certs(sys.argv[1])
