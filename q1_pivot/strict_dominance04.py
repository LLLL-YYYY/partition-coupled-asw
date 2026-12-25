"""Compare strict new upper grid numerators against a LOWER enclosure of the
reference mathematical row relaxation, independent integer arithmetic.
No appeal to floating differences or reported rounding."""
import numpy as np,json,hashlib,time,sys
from scipy.spatial.distance import pdist,squareform
from original_protocol import load,ref
from independent_phase03 import load as load_independent
Q=1<<30
def ceildiv(a,b):return -((-a)//b)
def lower(D):
 n=len(D); out=np.zeros((n,n-1),dtype=np.int64)
 for i,row in enumerate(D):
  l=[];h=[]
  for j,x in enumerate(row):
   if i==j:continue
   a,b=float(x).as_integer_ratio();a*=1<<24;l.append(a//b);h.append(ceildiv(a,b))
  lo=sorted(l);hi=sorted(h)
  # exact order statistics of corresponding true row distances are enclosed
  p=0;tlo=sum(lo);plo=0
  for t in range(1,n-1):
   p+=hi[t-1];plo+=lo[t-1]
   a=p*(n-1-t);b=(tlo-plo)*t
   out[i,t]=(b-a)*Q//max(a,b) if max(a,b) else 0
 return out
def integer_lower(A,q,hi):
 return int(A[:,q-1:hi].max(1).sum(dtype=np.int64))
def one(name,independent=False):
 st=time.perf_counter()
 if independent:
  z=json.load(open('independent_'+name+'.json'));D=squareform(pdist(load_independent(name)))
 else:
  X,met=load(name);D=squareform(pdist(X,metric=met));z=json.load(open('sweep_'+name+'.json'))
 n=len(D);den=n*Q;assert hashlib.sha256(D.tobytes()).hexdigest()==z['D_sha']
 A=lower(D);rows=[]
 for r in z['results']:
  k,q=r.get('k',z.get('k')),r['q'];cert=r['full_cert']['ub']
  b=integer_lower(A,q,n-(k-1)*q);assert cert<b
  rows.append(dict(k=k,q=q,scope='fixed',reference_lower=b,cert=cert,strict_margin=b-cert,den=den))
 if not independent:
  for q,suffix in [(1,'0'),(ref[name][1],'minq_unrestricted')]:
   r=json.load(open(f'size_pair_{name}_{suffix}.json'));b=integer_lower(A,q,n-q)
   # only independently replayed unpriced pair needed for strict proof
   assert r['k']==0 and r['q']==q and r['upper']<b
   rows.append(dict(k=None,q=q,scope='unpriced_pair',reference_lower=b,cert=r['upper'],strict_margin=b-r['upper'],den=den))
 out=dict(name=name,all_strict=True,rows=rows,secs=time.perf_counter()-st)
 json.dump(out,open('strict_dominance_'+name+'.json','w'),indent=2)
 print(name,len(rows),min(x['strict_margin']/den for x in rows),out['secs'],flush=True)
if __name__=='__main__':one(sys.argv[1],len(sys.argv)>2)
