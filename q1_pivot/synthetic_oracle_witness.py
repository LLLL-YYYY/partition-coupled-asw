"""Known generating labels are explicitly oracle feasible partitions, not learned clustering.
Stream all distances and integer lower/upper ASW enclosure of the partition."""
import numpy as np,hashlib,json,time,sys
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs
from cross_mass_cert import ratio_grid,Q
spec=[(400,64,5,6),(400,64,2,2),(400,128,7,3),(1000,300,5,2),(10000,32,20,2),(10000,1024,20,4)]
def main(i):
 n,d,k,s=spec[i];X,y=make_blobs(n_samples=n,n_features=d,centers=k,cluster_std=s,random_state=0);sizes=np.bincount(y);st=time.perf_counter();sha=hashlib.sha256()
 lb=0;ub=0
 for a in range(0,n,64):
  D=cdist(X[a:a+64],X);z=y[a:a+len(D)]
  D[np.arange(len(D)),a+np.arange(len(D))]=0;sha.update(memoryview(D))
  lo=np.floor(np.ldexp(D,24)).astype(np.int64);hi=np.ceil(np.ldexp(D,24)).astype(np.int64)
  for row,j in enumerate(z):
   ownL=int(lo[row,y==j].sum());ownH=int(hi[row,y==j].sum());p=int(sizes[j])-1
   # direct rational bounds for closest external mean; choose exact min via Fraction
   from fractions import Fraction as F
   extL=min(F(int(lo[row,y==t].sum()),int(sizes[t])) for t in range(k) if t!=j)
   extH=min(F(int(hi[row,y==t].sum()),int(sizes[t])) for t in range(k) if t!=j)
   aa=F(ownH,p);bb=extL;v=(bb-aa)/max(bb,aa) if max(bb,aa) else F(0);lb+=(v.numerator*Q)//v.denominator
   aa=F(ownL,p);bb=extH;v=(bb-aa)/max(bb,aa) if max(bb,aa) else F(0);ub+=-((-v.numerator*Q)//v.denominator)
 h=sha.hexdigest();dense=json.load(open('dense_synth_'+str(i)+'.json'));assert dense['D_sha']==h
 sr=json.load(open('stream_synth_'+str(i)+'.json'));assert sr['cert']>=lb
 r=dict(n=n,d=d,k=k,std=s,lower=lb,upper=ub,den=n*Q,lower_value=lb/(n*Q),upper_value=ub/(n*Q),stream_cert=sr['cert_value'],D_sha=h,secs=time.perf_counter()-st,kind='oracle generating label partition; not a trained clustering')
 json.dump(r,open('synthetic_oracle_'+str(i)+'.json','w'),indent=2);print(r,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
