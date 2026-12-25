import json,hashlib,zipfile
from pathlib import Path
from urllib.request import urlretrieve
import pandas as pd,numpy as np
from scipy.spatial.distance import pdist,squareform
from triad06 import triad
from small_analytic_panel06 import run
spec={'tictactoe':('101/tic+tac+toe+endgame','https://doi.org/10.24432/C5688J','tic-tac-toe.data',958,9),'votes':('105/congressional+voting+records','https://doi.org/10.24432/C5C01P','house-votes-84.data',435,16)}
root=Path('fresh_data06');out=[];manifest={}
for name,(uri,doi,fn,n,d) in spec.items():
    url='https://archive.ics.uci.edu/static/public/'+uri+'.zip';p=root/(name+'.zip')
    try:
      urlretrieve(url,p)
      with zipfile.ZipFile(p) as f:f.extractall(root/name);files=f.namelist()
      C=pd.read_csv(next((root/name).rglob(fn)),header=None,keep_default_na=False)
      C=C.iloc[:,:-1] if name=='tictactoe' else C.iloc[:,1:]
      X=np.column_stack([pd.factorize(C[c],sort=True)[0] for c in C.columns]).astype(float);assert X.shape==(n,d)
      D=squareform(pdist(X,'hamming'));h=hashlib.sha256(D.tobytes()).hexdigest()
      manifest[name]=dict(url=url,doi=doi,n=n,d=d,metric='hamming',archive_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),D_sha=h,files=files,missing='literal third category' if name=='votes' else 'none')
      for q in (1,2):
        a=run(D,name,q,None);b=triad(D,name,q)
        out.append(dict(name=name,q=q,ref=a['reference_lower'],pair=a['upper'],pair_strict=a['strict'],triad=b['upper'],triad_strict=b['strict'],combined=min(a['upper'],b['upper']),D_sha=h))
    except Exception as e:manifest[name]=dict(url=url,doi=doi,error=repr(e));print(name,repr(e),flush=True)
    json.dump(manifest,open('TRIAD_SOURCE_MANIFEST_PHASE06.json','w'),indent=2);json.dump(out,open('triad_fresh06.json','w'),indent=2)
print('COMPLETE',len(out),flush=True)
