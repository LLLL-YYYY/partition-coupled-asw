import hashlib,json,zipfile,time
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np,pandas as pd
from scipy.spatial.distance import pdist,squareform
from sklearn.preprocessing import StandardScaler
from small_analytic_panel06 import run as analytic
from small_panel06 import run as amgm
spec={
'ecoli':('39/ecoli','https://doi.org/10.24432/C5388M',336,7,'euclidean'),
'sonar':('151/connectionist+bench+sonar+mines+vs+rocks','https://doi.org/10.24432/C5T01Q',208,60,'euclidean'),
'vehicle':('149/statlog+vehicle+silhouettes','https://doi.org/10.24432/C5HG6N',846,18,'euclidean'),
'car':('19/car+evaluation','https://doi.org/10.24432/C5JP48',1728,6,'hamming')}
root=Path('fresh_data06');root.mkdir(exist_ok=True)
manifest={};out=[]
for name,(path,doi,N,d,metric) in spec.items():
    uri='https://archive.ics.uci.edu/static/public/'+path+'.zip'
    p=root/(name+'.zip')
    try:
        urlretrieve(uri,p)
        with zipfile.ZipFile(p) as z:
            z.extractall(root/name);files=z.namelist()
        print(name,files,flush=True)
        f=root/name
        if name=='ecoli':X=pd.read_csv(next(f.rglob('ecoli.data')),header=None,sep=r'\s+').iloc[:,1:-1].to_numpy(float)
        elif name=='sonar':X=pd.read_csv(next(f.rglob('sonar.all-data')),header=None).iloc[:,:-1].to_numpy(float)
        elif name=='vehicle':
            parts=sorted(f.rglob('xaa.dat'))+sorted(f.rglob('xab.dat'))+sorted(f.rglob('xac.dat'))+sorted(f.rglob('xad.dat'))+sorted(f.rglob('xae.dat'))+sorted(f.rglob('xaf.dat'))+sorted(f.rglob('xag.dat'))+sorted(f.rglob('xah.dat'))+sorted(f.rglob('xai.dat'))
            assert len(parts)==9,parts
            X=pd.concat([pd.read_csv(x,header=None,sep=r'\s+') for x in parts]).iloc[:,:-1].to_numpy(float)
        else:
            C=pd.read_csv(next(f.rglob('car.data')),header=None).iloc[:,:-1]
            X=np.column_stack([pd.factorize(C[c],sort=True)[0] for c in C.columns]).astype(float)
        assert X.shape==(N,d),X.shape
        if metric=='euclidean':X=StandardScaler().fit_transform(X)
        D=squareform(pdist(X,metric=metric));h=hashlib.sha256(D.tobytes()).hexdigest()
        manifest[name]=dict(url=uri,doi=doi,archive_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),n=N,d=d,metric=metric,files=files,D_sha=h,license='UCI CC BY 4.0')
        for q in (1,2):
            a=amgm(D,name,q,None);b=analytic(D,name,q,None)
            out.append(dict(name=name,q=q,ref=b['reference_lower'],amgm=a['upper'],analytic=b['upper'],strict=b['strict'],rel=b['rel'],selected=b['selected'],D_sha=h))
    except Exception as e:
        manifest[name]=dict(url=uri,doi=doi,error=repr(e));print('ERROR',name,repr(e),flush=True)
    json.dump(manifest,open('FRESH_SOURCE_MANIFEST_PHASE06.json','w'),indent=2);json.dump(out,open('fresh_panel06.json','w'),indent=2)
print('COMPLETE',len(out),flush=True)
