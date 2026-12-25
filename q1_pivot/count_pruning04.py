"""Certify exclusion of counts using same min size and an exact feasible incumbent.
No class labels used. This is a diagnostic, not an optimal k prediction."""
from fractions import Fraction as F
import numpy as np,json,time,hashlib,sys
from scipy.spatial.distance import pdist,squareform
from original_protocol import load
from strict_dominance04 import lower,integer_lower,Q
import kmedoids
from sklearn.metrics import silhouette_score

def feasible(D,z):
 n=len(D);z=np.asarray(z,dtype=np.int64);names,zz,counts=np.unique(z,return_inverse=True,return_counts=True);k=len(names)
 lower=upper=0
 for i,row in enumerate(D):
  L=[0]*k;H=[0]*k
  for j,v in enumerate(row):
   a,b=float(v).as_integer_ratio();a*=1<<24;c=int(zz[j]);L[c]+=a//b;H[c]+=-((-a)//b)
  c=int(zz[i]);cnt=int(counts[c]); 
  if cnt==1:continue
  amin=F(L[c],cnt-1);amax=F(H[c],cnt-1)
  bmin=min(F(L[j],int(counts[j]))for j in range(k)if j!=c);bmax=min(F(H[j],int(counts[j]))for j in range(k)if j!=c)
  def ph(a,b):return (b-a)/max(a,b) if max(a,b) else F(0)
  fl=ph(amax,bmin)*Q;fu=ph(amin,bmax)*Q
  lower+=fl.numerator//fl.denominator;upper+=-((-fu.numerator)//fu.denominator)
 return lower,upper,int(counts.min())
if __name__=='__main__':
 name=sys.argv[1];st=time.perf_counter();o=json.load(open('original_'+name+'.json'));u=json.load(open('unrestricted_q_'+name+'.json'))
 X,metric=load(name);D=squareform(pdist(X,metric=metric));assert hashlib.sha256(D.tobytes()).hexdigest()==o['D_sha']
 z=np.asarray(kmedoids.pamsil(diss=D,medoids=o['k'],random_state=42).labels)
 fl,fu,q=feasible(D,z);den=len(D)*Q;assert q==o['ref_min']
 score=float(silhouette_score(D,z,metric='precomputed'));assert fl/den<=score<=fu/den and abs(score-o['pamsil_asw'])<1e-12
 prior=integer_lower(lower(D),q,len(D)-q)
 pruned=[r['k'] for r in u['rows'] if r['ub']<fl]
 out=dict(name=name,n=len(D),q=q,incumbent_k=o['k'],labels=z.tolist(),lower=fl,upper=fu,den=den,reference_lower=prior,pruned=pruned,original_excludes=prior<fl,secs=time.perf_counter()-st)
 json.dump(out,open('count_pruning_'+name+'.json','w'),indent=2);print(name,fl/den,fu/den,pruned,out['original_excludes'],flush=True)
