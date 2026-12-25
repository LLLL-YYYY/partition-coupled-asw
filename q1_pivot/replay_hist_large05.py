"""Complete integer aggregate and interval-coverage replay; sampled independent
sorted-distance endpoint checks on 16 predetermined source rows. No claim of
rebuilding every band for all 40,000 rows."""
import numpy as np,hashlib,json,sys,time
from pathlib import Path
from scipy.spatial.distance import cdist
Q=1<<30
def up(a,b):return -((-a)//b) if b else 0
view=sys.argv[1];accel=len(sys.argv)>2 and sys.argv[2]=='accel';m=json.load(open(f'aloi_hist_accel_{view}.json' if accel else f'aloi_hist_stream_{view}.json'));e=json.load(open(f'aloi_fast_stream_{view}.json'));n,k,q=m['n'],m['k'],m['q'];legal=n-(k-1)*q
X=np.load(Path('aloi_blocks_'+view)/'X.npy');assert hashlib.sha256(X.tobytes()).hexdigest()==e['X_sha']
folder=Path(m.get('blocks_folder','aloi_hist_blocks_exact_'+view));files=sorted(folder.glob('block_*.npz'));assert len(files)==(n+63)//64
rng=np.random.default_rng(20261225);checkids=set(rng.choice(n,16,replace=False).tolist());L=m['price_num']*(Q//m['price_den']);ub=wit=0;bands=0;rows=0;endpoint_checks=0;ref=0
for t,f in enumerate(files):
 z=np.load(f);i=t*64;assert f.name==f'block_{i:05d}.npz' and str(z['hash'])==e['block_hashes'][t]
 A,B,U,ln=[z[s].astype(np.int64) for s in ('A','B','U','lens')];l=len(ln);assert l==min(64,n-i) and len(A)==len(B)==len(U)==int(ln.sum()) and np.all(ln>0)
 st=np.r_[0,ln.cumsum()[:-1]];en=ln.cumsum()-1
 assert np.all(A[st]==q) and np.all(B[en]==legal) and np.all(A<=B)
 mask=np.ones(len(A)-1,bool);mask[en[:-1]]=False;assert np.all(A[1:][mask]==B[:-1][mask]+1)
 ub+=int(np.maximum.reduceat(U-L//(B if L>=0 else A),st).sum(dtype=np.int64));bands+=len(U);rows+=l;wit+=int(z['legal_witness']);ref+=float(z['ref'])
 checked=[j for j in checkids if i<=j<i+l]
 if not checked:continue
 D=cdist(X[i:i+l],X,metric='cityblock').astype(np.float32);D[np.arange(l),i+np.arange(l)]=0
 assert hashlib.sha256(D.tobytes()).hexdigest()==str(z['hash'])
 for j in checked:
  lo=[];hi=[]
  for ind,d in enumerate(D[j-i]):
   if ind==j:continue
   x,y=float(d).as_integer_ratio();x*=1<<24;lo.append(x//y);hi.append(up(x,y))
  p=[0];h=[0]
  for v in sorted(lo):p.append(p[-1]+v)
  for v in sorted(hi,reverse=True):h.append(h[-1]+v)
  for r in range(st[j-i],en[j-i]+1):
   a,b,u=map(int,(A[r],B[r],U[r]));aa=p[a-1]*(n-b);bb=h[n-b]*(a-1)
   assert up((bb-aa)*Q,max(aa,bb))<=u
   endpoint_checks+=1
ub+=k*L
assert ub==m['ub'] and rows==n and bands==m['bands'] and wit==m['old_legal_witness_lower']
assert abs(ref/n-m['old_author'])<1e-14 and ub<e['old2_lower']
out=dict(view=view,rows=rows,blocks=len(files),bands=bands,integer_upper=ub,sampled_rows=len(checkids),sampled_endpoint_checks=endpoint_checks,strict_original=True,strict_legal_s2=ub<wit,den=n*Q)
json.dump(out,open(f'aloi_hist_accel_replay_{view}.json' if accel else f'aloi_hist_replay_{view}.json','w'),indent=2);print(out)
