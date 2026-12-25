"""UCI raw-file equivalents of pinned author notebook.
ARFF files not in repo: use original raw columns/order, report counts and output agreement.
Run target k and compare exact same min-cluster constraint; float pilot for k>2.
"""
import os,sys,time,json,hashlib,tarfile
import numpy as np,pandas as pd,kmedoids
from scipy.spatial.distance import pdist,squareform
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler,RobustScaler,normalize
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from silhouette_upper_bound import upper_bound_samples
from largest_cluster import run as largest
from cross_mass import run as cross
from cross_mass_cert import certify
ROOT='original_data'
ref={'ceramic':(2,44,0.358,0.621,0.403,88),'rna':(5,77,.225,.419,.323,801),'wine':(3,53,.315,.649,.450,178),'wdbc':(2,46,.348,.621,.455,382),'customers':(2,170,.400,.951,.574,378),'dermatology':(6,21,.455,.836,.704,366),'optdigits':(10,50,.180,.620,.463,2296),'heart':(2,83,.161,.600,.279,231)}
def load(name):
    path=f'{ROOT}/{name}'
    if name=='ceramic':
        df=pd.read_csv(path+'/Chemical Composion of Ceramic.csv');X=StandardScaler().fit_transform(df.drop(columns=['Ceramic Name','Part']));return X,'cityblock'
    if name=='rna':
        with tarfile.open(path+'/TCGA-PANCAN-HiSeq-801x20531.tar.gz') as f:
            file=[v for v in f.getmembers() if v.name.endswith('/data.csv')][0]
            X=pd.read_csv(f.extractfile(file)).select_dtypes(include='number').to_numpy()
        return X,'euclidean'
    if name=='wine':
        X=pd.read_csv(path+'/wine.data',header=None).iloc[:,1:].to_numpy();return StandardScaler().fit_transform(X),'cityblock'
    if name=='wdbc':
        X=pd.read_csv(path+'/wdbc.data',header=None).iloc[:,2:].to_numpy();X=StandardScaler().fit_transform(X);mask=(np.abs(zscore(X))<2).all(1);return X[mask],'euclidean'
    if name=='customers':
        X=RobustScaler().fit_transform(pd.read_csv(path+'/Wholesale customers data.csv').drop(columns=['Channel']));mask=(np.abs(zscore(X))<2).all(1);return X[mask],'cosine'
    if name=='dermatology':
        X=pd.read_csv(path+'/dermatology.data',header=None,na_values='?').iloc[:,:-1].to_numpy();X=SimpleImputer(strategy='mean').fit_transform(X);return normalize(StandardScaler().fit_transform(X),norm='l2'),'cosine'
    if name=='optdigits':
        X=pd.concat([pd.read_csv(path+'/optdigits.tra',header=None),pd.read_csv(path+'/optdigits.tes',header=None)]).iloc[:,:-1].to_numpy()
        X=StandardScaler().fit_transform(X);std=X.std(0);std[std==0]=1;X=X[(np.abs((X-X.mean(0))/std)<2).all(1)];return X,'euclidean'
    if name=='heart':
        X=pd.read_csv(path+'/heart.dat',sep=r'\s+',header=None).iloc[:,:-1];X=pd.get_dummies(X,columns=[2,6,10,12],drop_first=True);X=StandardScaler().fit_transform(X.to_numpy());return X[(np.abs(zscore(X))<3).all(1)],'euclidean'
    raise ValueError(name)
def main(name):
    k,mref,aswref,ubref,ubmref,nref=ref[name];X,metric=load(name);D=squareform(pdist(X,metric=metric));n=len(D)
    assert n==nref,(name,n,nref)
    st=time.perf_counter();b=float(upper_bound_samples(D).mean());dt=time.perf_counter()-st
    # Author min size fixed before results; actual author-code lower bound separately.
    st=time.perf_counter();bm=float(upper_bound_samples(D,m=mref).mean());dtm=time.perf_counter()-st
    st=time.perf_counter();r=largest(D,ks=(k,),min_size=mref)[0];r0=largest(D,ks=(k,),min_size=1)[0];cc=time.perf_counter()-st
    rec=dict(name=name,n=n,d=X.shape[1],metric=metric,k=k,ref_min=mref,ref_asw=aswref,ref_ub=ubref,ref_ubm=ubmref,author_ub=b,author_ubm=bm,largest_m=r,largest_unrestricted=r0,author_sec=dt,author_m_sec=dtm,ours_both_sec=cc,D_sha=hashlib.sha256(D.tobytes()).hexdigest(),source_zip_sha=hashlib.sha256(open(ROOT+'/'+name+'.zip','rb').read()).hexdigest())
    if k==2:
        v=cross(D);cert=certify(D,v['rows'])
        rec.update(cross_k2=v,cross_cert=cert,restricted_cert=float(max(q['cert'] for q in cert['rows'] if q['m']>=mref)/cert['den']))
    file='original_'+name+'.json'
    json.dump(rec,open(file,'w'),indent=2);print(name,'bounds',b,bm,r['largest_cross'],r0['largest_cross'],rec.get('restricted_cert'),flush=True)
    # Compute author's exact algorithm once, separately, for feasible values only.
    st=time.perf_counter()
    p=kmedoids.pamsil(diss=D,medoids=k,random_state=42)
    z=p.labels; asw=float(silhouette_score(D,z,metric='precomputed'));counts=np.bincount(z)
    rec.update(pamsil_asw=asw,pamsil_sizes=counts.tolist(),pamsil_sec=time.perf_counter()-st)
    json.dump(rec,open(file,'w'),indent=2);print(name,'pamsil',asw,counts,rec['pamsil_sec'],flush=True)
if __name__=='__main__':
    main(sys.argv[1])
