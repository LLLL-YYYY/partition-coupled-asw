"""Replay every stored full fixed-k certificate on all 220 sweep settings."""
import json,hashlib,time,sys
from scipy.spatial.distance import pdist,squareform
from original_protocol import load
from replay_all import prepare,Q
from replay_independent_phase03 import one
name=sys.argv[1];z=json.load(open('sweep_'+name+'.json'));X,metric=load(name);D=squareform(pdist(X,metric=metric));n=len(D)
assert hashlib.sha256(D.tobytes()).hexdigest()==z['D_sha']
expected=sorted({(k,q) for k in range(2,16) for q in (1,max(1,n//(4*k)))})
assert sorted((r['k'],r['q']) for r in z['results'])==expected
st=time.perf_counter();U,C,P,TH,lo,hi=prepare(D)
out=dict(name=name,n=n,D_sha=z['D_sha'],results=[])
for r in z['results']:
 f=r['full_cert'];assert f['D_sha']==z['D_sha'] and f['k']==r['k'] and f['min_size']==r['q'] and f['ub']/f['den']==r['cert']
 a=one(D,U,C,P,TH,f);out['results'].append(a)
 print(name,a,flush=True)
 json.dump(out,open('sweep_replay_'+name+'.json','w'),indent=2)
out['profiles']=sum(a['profiles'] for a in out['results']);out['secs']=time.perf_counter()-st;out['all_same']=all(a['same'] for a in out['results'])
json.dump(out,open('sweep_replay_'+name+'.json','w'),indent=2);print('COMPLETE',name,len(out['results']),out['profiles'],out['secs'],flush=True)
