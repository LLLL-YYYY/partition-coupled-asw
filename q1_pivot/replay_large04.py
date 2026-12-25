"""Replay all saved exact line-hull rows with independent NumPy integer
reduceat, verifying complete block coverage and recorded input hashes.
This checks aggregation/price arithmetic, not rebuilding every 1.6B rank."""
import numpy as np,json,hashlib,sys
from pathlib import Path
Q=1<<30
view=sys.argv[1];r=json.load(open('aloi_fast_stream_'+view+'.json'));folder=Path('aloi_blocks_'+view);X=np.load(folder/'X.npy');n=r['n'];assert X.shape==(n,r['d']) and hashlib.sha256(X.tobytes()).hexdigest()==r['X_sha']
L=int(r['price_num'])*(Q//r['price_den']);v=0;tot=np.zeros(5,dtype=np.int64);lines=0;rows=0
files=list(sorted(folder.glob('block_*.npz')));assert len(files)==(n+63)//64
for i,file in enumerate(files):
 assert file.name==f'block_{i*64:05d}.npz';z=np.load(file);assert str(z['hash'])==r['block_hashes'][i]
 S=z['S'].astype(np.int64);U=z['U'].astype(np.int64);lens=z['lens'].astype(np.int64);assert len(lens)==min(64,n-i*64) and int(lens.sum())==len(S)==len(U)
 start=np.r_[0,lens.cumsum()[:-1]];assert np.all(lens>0);assert np.all(S>=r['q']) and np.all(S<=r.get('candidate_hi',n-(r['k']-1)*r['q']))
 v+=int(np.maximum.reduceat(U-L//S,start).sum(dtype=np.int64));tot+=z['tot'].sum(axis=0,dtype=np.int64);rows+=len(lens);lines+=len(S)
v+=L*r['k'];assert v==r['ub'] and rows==n and lines==r['hull_lines']
assert tot.tolist()==[r[x] for x in ['old1_upper','old1_lower','old2_upper','old2_lower','relaxed_size_lower' if 'relaxed_size_lower'in r else 'legal_lower']]
assert v<r['old2_lower']
out=dict(view=view,rows=rows,blocks=len(files),lines=lines,ub=v,den=r['den'],strict_lower_margin=r['old2_lower']-v,same=True)
json.dump(out,open(f'aloi_large_replay_{view}.json','w'),indent=2);print(out)
