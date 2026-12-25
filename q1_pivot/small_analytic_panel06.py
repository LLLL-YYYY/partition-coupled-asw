import ast,os,tarfile,json,hashlib,time,sys
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,RobustScaler,normalize
from sklearn.impute import SimpleImputer
from scipy.stats import zscore
from scipy.spatial.distance import pdist,squareform
from cross_mass_cert import ratio_grid
from pair_analytic06 import *
from fractional_pair06 import greedy
# Use exactly the previous loader functions, without importing unrelated model modules.
ROOT='original_data'
def get_loader(path):
 node=next(x for x in ast.parse(Path(path).read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='load')
 scope=globals().copy();exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),scope);return scope['load']
orig=get_loader('original_protocol.py');ind=get_loader('independent_phase03.py')
def specific_bands(n,q):
 ls=[];rs=[];l=max(1,q-1);h=n-q-1
 while l<=h:
    r=min(h,l if l<=64 else max(l,int(l*1.12)));ls.append(l);rs.append(r);l=r+1
 return np.array(ls,np.int64),np.array(rs,np.int64)
def run(D,name,q,previous):
 n=len(D);assert D.dtype==np.float64 and np.isfinite(D).all() and np.all(D>=0) and np.array_equal(D,D.T)
 assert n*n*max(1,float(D.max()))*2**24<2**60
 lo=np.floor(np.ldexp(D,24)).astype(np.int64);hi=np.ceil(np.ldexp(D,24)).astype(np.int64)
 sl=np.sort(lo,axis=1);sh=np.sort(hi,axis=1);pl=np.cumsum(sl,axis=1);ph=np.cumsum(sh,axis=1);th=ph[:,-1];tl=pl[:,-1]
 t=np.arange(max(1,q-1),n-q,dtype=np.int64)
 aa=pl[:,t]*(n-1-t);bb=(th[:,None]-ph[:,t])*t
 U=ratio_grid(bb-aa,np.maximum(aa,bb),True)
 aa=ph[:,t]*(n-1-t);bb=(tl[:,None]-pl[:,t])*t
 L=ratio_grid(bb-aa,np.maximum(aa,bb),False)
 u=U.max(1);l=L.max(1)
 if q==1:u=np.maximum(0,u);l=np.maximum(0,l)
 ls,rs=specific_bands(n,q);p=make_profile(D,ls,rs,0,min(12,n-1));p['a']=pl[:,ls[0]]//ls[0]
 I=np.repeat(np.arange(n),p['near'].shape[1]);J=p['near'].ravel();aa=np.minimum(I,J);bb=np.maximum(I,J);_,take=np.unique(aa*n+bb,return_index=True)
 E=np.c_[aa[take],bb[take]];dl=lo[E[:,0],E[:,1]]
 dh=np.empty(len(E),np.int64)
 # Direct arbitrary dissimilarity difference upper: both directions.
 for a in range(0,len(E),256):
    i,j=E[a:a+256].T
    dh[a:a+len(i)]=np.maximum((hi[i]-lo[j]).max(1),(hi[j]-lo[i]).max(1))
 out=coupled(n,ls,rs,p['P'],p['V'],p['F'],u,p['a'],E,dl,dh,0);w=greedy(n,E,out);sel=np.flatnonzero(w)
 for e in sel:
    i,j=map(int,E[e]);assert tuple(out[e])==pairpy(n,ls,rs,p,i,j,int(dl[e]),int(dh[e]),0,u)
 loss=int(out[sel,2].sum());ub=int(u.sum())-loss;refl=int(l.sum())
 o=dict(name=name,q=q,k=None,n=n,den=n*Q,reference_lower_num=refl,reference_upper_num=int(u.sum()),reference_lower=refl/(n*Q),upper_num=ub,upper=ub/(n*Q),strict=refl>ub,rel=(refl-ub)/refl if refl else None,previous=previous,previous_change=None if previous is None else previous-ub/(n*Q),edges=len(E),positive=int((out[:,2]>0).sum()),selected=len(sel),loss=loss,exact_python_replay=len(sel))
 print(o,flush=True)
 np.savez_compressed(f'small_analytic06_{name}_q{q}.npz',edges=E[sel],dl=dl[sel],dh=dh[sel],out=out[sel],u=u,ls=ls,rs=rs,P=p['P'],V=p['V'],F=p['F'],amin=p['a'])
 return o
if __name__=='__main__':
 names='seeds glass ionosphere libras segment multiple'.split();old=json.load(open('INDEPENDENT_SOURCE_MANIFEST_PHASE05.json'));now=json.load(open('INDEPENDENT_SOURCE_MANIFEST.json'));assert all(old[n]['sha256']==now[n]['sha256'] for n in names)
 originals='ceramic wine wdbc customers heart dermatology rna optdigits'.split();phase={r['name']:r for r in json.load(open('phase03_summary.json'))['original']}
 allrows=[]
 for name in names+originals:
    if name in names:
        X=ind(name);D=squareform(pdist(X));base=json.load(open(f'independent_{name}.json'));qs=[(1,None),(2,None)]
    else:
        X,metric=orig(name);D=squareform(pdist(X,metric=metric));base=json.load(open(f'original_{name}.json'));o=json.load(open(f'unrestricted_q_{name}.json'));v=o['final_ub']
        if base['k']==2 and base['n']//base['ref_min']==2:v=min(v,phase[name]['new'])
        qs=[(1,phase[name]['unrestricted_new']),(base['ref_min'],v)]
    assert hashlib.sha256(D.tobytes()).hexdigest()==base['D_sha'],(name,'matrix hash')
    for q,old in qs:
        r=run(D,name,q,old);r['D_sha']=base['D_sha'];allrows.append(r)
        json.dump(allrows,open('small_analytic_panel06.json','w'),indent=2)
 print('COMPLETE',len(allrows),flush=True)
