"""Independent exact replay of every legal count in original UB_q family."""
from replay_all import prepare,Q
from replay_independent_phase03 import one
from original_protocol import load
from scipy.spatial.distance import pdist,squareform
import json,hashlib,time,sys
name=sys.argv[1]; st=time.perf_counter()
z=json.load(open('unrestricted_q_'+name+'.json'))
X,metric=load(name);D=squareform(pdist(X,metric=metric))
assert hashlib.sha256(D.tobytes()).hexdigest()==z['D_sha']
n=len(D);q=z['q'];assert z['n']==n
assert [r['k'] for r in z['rows']]==list(range(2,n//q+1))
U,C,P,TH,lo,hi=prepare(D)
out=dict(name=name,n=n,q=q,D_sha=z['D_sha'],counts=[],den=n*Q)
for r in z['rows']:
 assert r['D_sha']==z['D_sha'] and r['min_size']==q and r['den']==n*Q
 a=one(D,U,C,P,TH,r);out['counts'].append(a)
 print(name,a,flush=True)
 json.dump(out,open('replay_unrestricted_'+name+'.json','w'),indent=2)
out['max_ub']=max(a['ub'] for a in out['counts'])
out['saved_max_ub']=max(a['ub'] for a in z['rows'])
assert out['max_ub']<=out['saved_max_ub']
assert out['saved_max_ub']/(n*Q)==z['enumerated_ub']
out['profiles']=sum(a['profiles'] for a in out['counts'])
out['secs']=time.perf_counter()-st
out['full_coverage']=True
json.dump(out,open('replay_unrestricted_'+name+'.json','w'),indent=2)
print('COMPLETE',name,out['profiles'],out['max_ub']/out['den'],out['secs'],flush=True)
