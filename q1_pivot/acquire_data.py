import os,zipfile,hashlib,json
from urllib.request import urlretrieve
from concurrent.futures import ThreadPoolExecutor
spec=json.load(open('SOURCE_DATA_MANIFEST.json'))
root='original_data';os.makedirs(root,exist_ok=True)
def acquire(z):
    name,d=z;p=f'{root}/{name}.zip'
    if not os.path.exists(p):urlretrieve(spec['archive_base']+d['path'],p)
    h=hashlib.sha256(open(p,'rb').read()).hexdigest();assert h==d['sha256'],(name,h)
    with zipfile.ZipFile(p) as f:f.extractall(f'{root}/{name}')
    print(name,h,flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(acquire,spec['datasets'].items()))
