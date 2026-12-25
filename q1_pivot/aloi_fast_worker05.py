"""Deterministic exact hull block workers for untimed compute; not used for
single-process timing claims. Atomic PID-specific temporary files.
"""
from pathlib import Path
import numpy as np,hashlib,os,sys,time
from scipy.spatial.distance import cdist
from aloi_fast_stream04 import process
view=sys.argv[1];lo,hi=map(int,sys.argv[2:4]);folder=Path('aloi_blocks_'+view);X=np.load(folder/'X.npy');n,d=X.shape;k,q=1000,2;legal=n-(k-1)*q;st=time.perf_counter()
assert n==40000
for b in range(lo,hi):
 i=64*b;f=folder/f'block_{i:05d}.npz'
 if f.exists():continue
 D=cdist(X[i:i+64],X,metric='cityblock').astype(np.float32);D[np.arange(len(D)),i+np.arange(len(D))]=0
 S,U,lens,tot=process(D,legal)
 tmp=folder/f'.block_{i:05d}.{os.getpid()}.tmp.npz'
 np.savez(tmp,S=S,U=U,lens=lens,tot=tot,hash=hashlib.sha256(D.tobytes()).hexdigest());tmp.replace(f)
 if b%20==0:print(view,b,lo,hi,round(time.perf_counter()-st,2),flush=True)
print('COMPLETE',view,lo,hi,time.perf_counter()-st,flush=True)
