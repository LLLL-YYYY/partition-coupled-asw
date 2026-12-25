"""Independent exact integer replay of all eight primary known-k certificates.
No imports of production bound arithmetic/solver. Dataset loader is shared;
matrix bytes verified against the original receipt. Every possible largest size
is independently enumerated, and every selected price is read as a rational.
"""
import json,time,sys,hashlib,numpy as np
from scipy.spatial.distance import pdist,squareform
from fractions import Fraction as F
from original_protocol import load,ref
Q=1<<30
def ceildiv(a,b):return -((-a)//b)
def Ugrid(a,b):return ceildiv((b-a)*Q,max(a,b)) if max(a,b) else 0
def prepare(D):
    n=len(D);N=n-1
    lo=[[0]*n for _ in range(n)];hi=[[0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i,n):
            a,b=float(D[i,j]).as_integer_ratio();a*=1<<24
            lo[i][j]=lo[j][i]=a//b;hi[i][j]=hi[j][i]=ceildiv(a,b)
    TL=[sum(row) for row in lo];TH=[sum(row) for row in hi]
    C=[0]*n;P=[];U=[]
    for i in range(n):
        p=np.cumsum(sorted(lo[i]),dtype=np.int64).tolist();q=np.cumsum(sorted(hi[i]),dtype=np.int64).tolist()
        P.append([a*Q//TH[i] if TH[i] else 0 for a in p])
        U.append([0]+[Ugrid(p[t]*(N-t),(TH[i]-q[t])*t) for t in range(1,n-1)])
        for j in range(n):
            if i!=j:C[j]+=min(Q,ceildiv(hi[i][j]*Q,TL[i])) if TL[i] else (Q if TH[i] else 0)
    return U,C,P,TH,lo,hi
def replay(name):
    st=time.perf_counter();r=json.load(open('largest_cert_'+name+'.json'));X,metric=load(name);D=squareform(pdist(X,metric=metric));n=len(D);N=n-1;k=r['k'];q=r['min_size']
    assert hashlib.sha256(D.tobytes()).hexdigest()==r['D_sha']
    U,C,P,TH,lo,hi=prepare(D)
    lams=set(F(z[key]) for z in r['rows'] if z.get('m')!=n-1 for key in ['lambda_cap','lambda_cross'])
    stores={}
    for l in lams:
        add=[ceildiv(-l.numerator*Q,l.denominator*s) for s in range(q,n)]
        stores[l]=np.maximum.accumulate(np.asarray(U,dtype=np.int64)[:,q-1:]+np.asarray(add,dtype=np.int64),axis=1)
    check=[];mset=[]
    for row in r['rows']:
        m=row['m'];L=n-m;A=L-1;cap=min(L,m-(k-2)*q);mset.append(m)
        if L==1:
            assert k==n and q==1;check.append(0);continue
        lc=F(row['lambda_cap']);lx=F(row['lambda_cross'])
        b=[x[L-1] for x in U];av=stores[lc][:,cap-q].tolist()
        capv=sum(b)+sum(sorted([x-y for x,y in zip(av,b)],reverse=True)[:m])+ceildiv(lc.numerator*Q*(k-1),lc.denominator)
        beta=F(row['beta']);assert 0<=beta<=1-F(m,2*N)
        c=1+F(m,A)-F(2*N,A)*beta;h=F(N*N,A*m)*beta*beta
        cQ=c*Q;csum=ceildiv(cQ.numerator*sum(t>0 for t in TH),cQ.denominator);adj=cQ.numerator//cQ.denominator
        av=stores[lx][:,cap-q].tolist()
        sc=[av[i]-(adj if TH[i] else 0)+ceildiv(h.numerator*(C[i]-P[i][m-1]),h.denominator) for i in range(n)]
        crossv=csum+sum(sorted(sc,reverse=True)[:m])+ceildiv(lx.numerator*Q*(k-1),lx.denominator)
        assert capv<=row['cap'] and crossv<=row['cross'],(name,m,capv,row['cap'],crossv,row['cross'])
        check.append(min(capv,crossv))
    expected=list(range((k-1)*q,n-(n+k-1)//k+1))
    assert mset==expected,(name,mset[:5],expected[:5],mset[-1],expected[-1])
    ub=max(check);assert ub<=r['ub'],(name,ub,r['ub'])
    out=dict(name=name,n=n,k=k,q=q,profiles=len(check),ub=ub,cert_ub=r['ub'],den=n*Q,ub_value=ub/(n*Q),same=ub==r['ub'],D_sha=r['D_sha'],secs=time.perf_counter()-st)
    # Separate previous stricter k=2 cross bound replay (same min q).
    if k==2 and name!='ceramic':
        rr=json.load(open('original_'+name+'.json'))['cross_cert'];bounds=[]
        for a in rr['rows']:
            m=a['m']
            if m<q:continue
            if m==1:continue
            beta=F(a['beta']);A=n-m-1
            aa=[u[m-1] for u in U];bb=[u[n-m-1] for u in U]
            c=1+F(m,A)-F(2*N,A)*beta;h=F(N*N,A*m)*beta*beta;cQ=c*Q
            csum=ceildiv(cQ.numerator*sum(t>0 for t in TH),cQ.denominator);adj=cQ.numerator//cQ.denominator
            capv=sum(bb)+sum(sorted([x-y for x,y in zip(aa,bb)],reverse=True)[:m])
            vs=[aa[i]-(adj if TH[i] else 0)+ceildiv(h.numerator*(C[i]-P[i][m-1]),h.denominator) for i in range(n)]
            v=min(capv,csum+sum(sorted(vs,reverse=True)[:m]));assert v<=a['cert'];bounds.append(v)
        if bounds:out['k2_replay_ub']=max(bounds);out['k2_replay_value']=max(bounds)/(n*Q);out['k2_replay_profiles']=len(bounds)
    json.dump(out,open('replay_'+name+'.json','w'),indent=2);print(out,flush=True)
if __name__=='__main__':replay(sys.argv[1])
