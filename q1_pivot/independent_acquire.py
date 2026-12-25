from urllib.request import urlretrieve
from concurrent.futures import ThreadPoolExecutor
import zipfile,hashlib,os,json
root='independent_data'
spec={'seeds':('236/seeds',210,7,3,'https://doi.org/10.24432/C5H30K'),'glass':('42/glass+identification',214,9,6,'https://archive.ics.uci.edu/dataset/42/glass+identification'),'ionosphere':('52/ionosphere',351,34,2,'https://doi.org/10.24432/C5W01B'),'libras':('181/libras+movement',360,90,15,'https://doi.org/10.24432/C5GC82'),'segment':('147/statlog+image+segmentation',2310,19,7,'https://doi.org/10.24432/C5P01G'),'multiple':('72/multiple+features',2000,649,10,'https://doi.org/10.24432/C5HC70')}
def run(it):
 name,(url,n,d,k,ref)=it
 p=f'{root}/{name}.zip';u='https://archive.ics.uci.edu/static/public/'+url+'.zip'
 try:
  urlretrieve(u,p);h=hashlib.sha256(open(p,'rb').read()).hexdigest()
  with zipfile.ZipFile(p) as z:z.extractall(f'{root}/{name}');files=z.namelist()
  print(name,h,files,flush=True)
  return name,dict(url=u,sha256=h,n=n,d=d,k=k,ref=ref,files=files)
 except Exception as e:
  print(name,repr(e),flush=True);return name,dict(url=u,error=repr(e),n=n,d=d,k=k,ref=ref)
with ThreadPoolExecutor(max_workers=4) as pool:out=dict(pool.map(run,spec.items()))
json.dump(out,open('INDEPENDENT_SOURCE_MANIFEST.json','w'),indent=2)
