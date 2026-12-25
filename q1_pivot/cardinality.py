import numpy as np,json,time
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import pdist,squareform
from sklearn.datasets import load_iris,load_wine,load_breast_cancer,load_digits
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from silhouette_pilot import setup
def run(D,profile=None):
    n=len(D); P,ds,t,opt,u,ranks,S=setup(D)
    out=[]
    for k in range(2,7):
        st=time.perf_counter();eligible=t<=n-k; V=S[:,eligible]; sizes=t[eligible]+1; inv=1/sizes
        base=float(V.max(1).mean())
        def val(lam):return float((V-lam*inv).max(1).mean()+lam*k/n)
        # Convex piecewise linear, lambda large enough because score [0,1] and slopes separated.
        res=minimize_scalar(val,bounds=(-n*n,n*n),method='bounded',options={'xatol':1e-8})
        row=dict(k=k,independent=base,dual=min(base,val(res.x)),lambda_=float(res.x),sec=time.perf_counter()-st)
        if k==2:
            left=[];right=[]
            start=time.perf_counter()
            for m in range(1,n//2+1):
                a=S[:,m-1];b=S[:,n-m-1]
                left.append(np.maximum(a,b).mean())
                # exact capacity relaxation for each fixed size profile
                delta=np.sort(a-b)
                right.append(float(b.mean()+delta[-m:].sum()/n))
            row.update(independent_profile=max(left),coupled_profile=max(right),profile_max_m=int(np.argmax(right)+1),profile_sec=time.perf_counter()-start)
        out.append(row)
    return out
if __name__=='__main__':
    for name,fn in [('wine',load_wine),('wdbc',load_breast_cancer),('iris',load_iris),('digits',load_digits)]:
        X=StandardScaler().fit_transform(fn().data);D=squareform(pdist(X));r=run(D)
        for row in r:
            k=row['k'];z=KMeans(n_clusters=k,random_state=4259,n_init=10).fit_predict(X);row['feasible']=float(silhouette_score(D,z,metric='precomputed'))
        print(name,json.dumps(r),flush=True)
        json.dump(r,open('cardinality_'+name+'.json','w'),indent=2)
