"""Independent Python exact integer verification of chosen disjoint pairs on
40k rows. Recomputes original row blocks and checks SHA. The global row ceiling
is the exact aggregate already independently replayed from all stored blocks."""
import numpy as np,json,hashlib,sys
from pathlib import Path
from scipy.spatial.distance import cdist
Q=1<<30
def cd(a,b):return -((-a)//b)
def score(w,v,t,r):
 a=w*r;b=v*t;return cd((b-a)*Q,max(a,b)) if max(a,b) else 0
view=sys.argv[1];cap=int(sys.argv[2]);m=json.load(open(f'aloi_sparse_pair_{view}_{cap}.json'));e=json.load(open(f'aloi_fast_stream_{view}.json'));X=np.load(Path('aloi_blocks_'+view)/'X.npy');assert hashlib.sha256(X.tobytes()).hexdigest()==e['X_sha'];n=len(X);q=2
def get(i):
 p=(i//64)*64;D=cdist(X[p:p+64],X,metric='cityblock').astype(np.float32);D[np.arange(len(D)),p+np.arange(len(D))]=0;assert hashlib.sha256(D.tobytes()).hexdigest()==e['block_hashes'][p//64];return D[i-p]
def rows(i,j,d):
 lo=[];hi=[];a=b=0
 for t,v in enumerate(d):
  if t==i:assert v==0;continue
  x,y=float(v).as_integer_ratio();x*=1<<24;l=x//y;h=cd(x,y)
  if t==j:a=l;b=h
  else:lo.append(l);hi.append(h)
 p=[0];r=[0]
 for x in sorted(lo):p.append(p[-1]+x)
 for x in sorted(hi,reverse=True):r.append(r[-1]+x)
 ins=[];out=[];base=-Q
 for s in range(q,n-q+1):
  t=s-1;v=n-s
  base=max(base,score(min(p[t],p[t-1]+a),max(r[v],r[v-1]+b),t,v))
  ins.append(score(p[t-1]+a,r[v],t,v));out.append(score(p[t],r[v-1]+b,t,v))
 return base,ins,out
loss=0;used=set()
for z in m['selected']:
 i,j=z['i'],z['j'];assert i not in used and j not in used;used.update([i,j])
 ui,a,b=rows(i,j,get(i));uj,c,d=rows(j,i,get(j))
 same=max(x+y for x,y in zip(a,c));pref=[];v=-(1<<60)
 for x in d:v=max(v,x);pref.append(v)
 diff=max(x+y for x,y in zip(b,reversed(pref)))
 pen=max(0,ui+uj-max(same,diff));assert [ui,uj,same,diff,pen]==[z[x] for x in ('ui','uj','same','different','penalty')]
 loss+=pen
assert m['upper_num']==e['old2_upper']-loss and loss==m['loss'] and m['upper_num']<e['old2_lower']
o=dict(view=view,cap=cap,chosen=len(m['selected']),replay_loss=loss,upper_num=m['upper_num'],reference_lower=e['old2_lower'],strict=True)
json.dump(o,open(f'aloi_sparse_pair_replay_{view}_{cap}.json','w'),indent=2);print(o)
