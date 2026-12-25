"""Integer-grid certification for known-k largest cluster bounds.
Reuse verified distance enclosure and row score arithmetic. All chosen multipliers
are quantized to rational dyadics, not trusted solver bounds.
"""
from fractions import Fraction as F
import numpy as np,json,time,sys,hashlib
from scipy.spatial.distance import pdist,squareform
from cross_mass_cert import Q,ratio_grid,ceilfrac,top_int
from largest_cluster import run
def rational(x):
    return F(round(float(x)*(1<<20)),1<<20)
def prepare(D):
    n=len(D);N=n-1
    assert D.dtype==np.float64 and np.all(np.isfinite(D)) and np.all(D>=0)
    assert np.array_equal(D,D.T) and not np.any(np.diag(D))
    assert n*n*max(1.,float(D.max()))*2.**24 < 2.**60
    lo=np.floor(np.ldexp(D,24)).astype(np.int64);hi=np.ceil(np.ldexp(D,24)).astype(np.int64)
    TL=lo.sum(1);TH=hi.sum(1);nz=TH>0
    PL=np.cumsum(np.sort(lo,axis=1),axis=1);PH=np.cumsum(np.sort(hi,axis=1),axis=1)
    t=np.arange(1,n-1);aa=PL[:,1:-1]*(N-t);bb=(TH[:,None]-PH[:,1:-1])*t
    U=np.c_[np.zeros(n,dtype=np.int64),ratio_grid(bb-aa,np.maximum(aa,bb),True)]
    R=ratio_grid(hi,TL[:,None],True);R=np.where((TL==0)[:,None]&nz[:,None],Q,R);R=np.clip(R,0,Q);np.fill_diagonal(R,0)
    C=R.sum(0,dtype=np.int64);P=np.clip(ratio_grid(PL,TH[:,None],False),0,Q)
    return U,C,P,nz
def certify(D,k,q,proposal=None):
    st=time.perf_counter();n=len(D);N=n-1
    if proposal is None:proposal=run(D,ks=(k,),min_size=q)[0]
    U,C,P,nz=prepare(D)
    sizes=np.arange(q,n)
    lams=set([F(0),rational(proposal['global_lambda'])])
    for x in proposal['rows']:
        if x.get('lambda_') is not None:lams.add(rational(x['lambda_']))
        if x.get('lambda_cap') is not None:lams.add(rational(x['lambda_cap']))
    store={}
    # small number of distinct lambdas, process separately; integer prefix maximum.
    for l in lams:
        assert n*(Q+ceilfrac(abs(l)*Q)) < (1<<60)
        adj=np.array([ceilfrac(-l*Q/int(s)) for s in sizes],dtype=np.int64)
        store[l]=np.maximum.accumulate(U[:,q-1:]+adj[None,:],axis=1)
    g=rational(proposal['global_lambda']);eligible=n-(k-1)*q
    independent=int(store[F(0)][:,eligible-q].sum())
    dual=min(independent,int(store[g][:,eligible-q].sum())+ceilfrac(g*Q*k))
    rows=[]
    for row in proposal['rows']:
        m=row['m'];L=n-m;A=L-1;cap=min(L,m-(k-2)*q)
        if L==1:rows.append(dict(m=m,bound=0));continue
        l1=rational(row['lambda_']);l2=rational(row.get('lambda_cap',row['lambda_']))
        b=U[:,L-1]
        av=store[l2][:,cap-q]
        cb=int(b.sum())+top_int(av-b,m)+ceilfrac(l2*Q*(k-1))
        a=store[l1][:,cap-q]
        beta=min(max(F(0),rational(row['beta'])),1-F(m,2*N))
        c=1+F(m,A)-F(2*N,A)*beta;h=F(N*N,A*m)*beta*beta;cQ=c*Q
        csum=ceilfrac(cQ*int(nz.sum()));sub=cQ.numerator//cQ.denominator
        v=C-P[:,m-1]
        assert n*(max(abs(int(a.min())),abs(int(a.max())))+abs(sub)+ceilfrac(h*max(abs(int(v.min())),abs(int(v.max()))))) < (1<<60)
        penalty=np.fromiter((-((-int(x)*h.numerator)//h.denominator) for x in v),dtype=np.int64,count=n)
        sc=a-nz.astype(np.int64)*sub+penalty
        cc=csum+top_int(sc,m)+ceilfrac(l1*Q*(k-1))
        rows.append(dict(m=m,cap=cb,cross=cc,bound=min(cb,cc),lambda_cross=str(l1),lambda_cap=str(l2),beta=str(beta)))
    upper=min(dual,max(x['bound'] for x in rows));den=n*Q
    return dict(n=n,k=k,min_size=q,den=den,independent=independent,dual=dual,ub=upper,ub_value=upper/den,best_m=max(rows,key=lambda x:x['bound'])['m'],D_sha=hashlib.sha256(D.tobytes()).hexdigest(),secs=time.perf_counter()-st,rows=rows)
if __name__=='__main__':
    from original_protocol import load,ref
    name=sys.argv[1];k,q,*_=ref[name];X,metric=load(name);D=squareform(pdist(X,metric=metric))
    c=certify(D,k,q);json.dump(c,open('largest_cert_'+name+'.json','w'),indent=2);print(name,{x:y for x,y in c.items() if x!='rows'},flush=True)
