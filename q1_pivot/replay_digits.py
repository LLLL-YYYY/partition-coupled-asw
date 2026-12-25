"""Independent exact Python integer replay for saved Digits binary64 bound.
Does not import production certifier; rational distance enclosure derived via as_integer_ratio.
"""
import numpy as np,hashlib,json,time
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist,squareform
from fractions import Fraction as F
Q=1<<30
def ceildiv(a,b):return -((-a)//b)
def ug(a,b):
    return ceildiv((b-a)*Q,max(a,b)) if max(a,b) else 0
def lg(a,b):
    return ((b-a)*Q)//max(a,b) if max(a,b) else 0
def main():
    t0=time.perf_counter();D=squareform(pdist(StandardScaler().fit_transform(load_digits().data)));n=len(D);N=n-1
    rec=json.load(open('cross_mass_cert_digits.json'))
    assert rec['n']==n
    # Start from exact float dyadics. Symmetry, diagonal, no signed or nonfinite.
    L=np.empty((n,n),dtype=np.int64);H=L.copy()
    for i in range(n):
        for j in range(i,n):
            a,b=float(D[i,j]).as_integer_ratio();a*=1<<24
            L[i,j]=L[j,i]=a//b;H[i,j]=H[j,i]=ceildiv(a,b)
    lo=L.tolist();hi=H.tolist()
    TL=[sum(row) for row in lo];TH=[sum(row) for row in hi]
    C=[0]*n;PL=[];U=[]
    # per-column cross mass and sorted row bounds
    for i in range(n):
        v=sorted(lo[i]);w=sorted(hi[i])
        p=[v[0]];q=[w[0]]
        for a,b in zip(v[1:],w[1:]):p.append(p[-1]+a);q.append(q[-1]+b)
        PL.append([p[a]*Q//TH[i] if TH[i] else 0 for a in range(n)])
        U.append([0]+[ug(p[a]*(N-a),(TH[i]-q[a])*a) for a in range(1,n-1)])
        for j in range(n):
            if i==j:continue
            C[j]+=min(Q,ceildiv(hi[i][j]*Q,TL[i])) if TL[i] else (Q if TH[i] else 0)
    SU=[0]*n;SL=[0]*n
    for i in range(n):
        for j in range(n):
            if i==j:continue
            SU[j]+=ug(TL[i]-lo[i][j],hi[i][j]*(n-2))
            SL[j]+=lg(TH[i]-hi[i][j],lo[i][j]*(n-2))
    best=-10**30;wc=[]
    for r in rec['rows']:
        m=r['m'];A=n-m-1
        a=[U[i][m-1] for i in range(n)];b=[U[i][n-m-1] for i in range(n)]
        cap=sum(b)+sum(sorted([x-y for x,y in zip(a,b)],reverse=True)[:m])
        if m==1:bound=max(SU)
        else:
            beta=F(r['beta']);assert 0<=beta<=1-F(m,2*N)
            c=1+F(m,A)-F(2*N,A)*beta;h=F(N*N,A*m)*beta*beta;cQ=c*Q
            # direct integer exact expression, outward grid; no floating point
            ns=sum(x>0 for x in TH);csum=ceildiv((cQ*ns).numerator,(cQ*ns).denominator)
            s=[]
            for i in range(n):
                cv= cQ.numerator//cQ.denominator if TH[i] else 0
                s.append(a[i]-cv+ceildiv(h.numerator*(C[i]-PL[i][m-1]),h.denominator))
            cbar=csum+sum(sorted(s,reverse=True)[:m]);bound=min(cap,cbar)
        # production grid may be slightly looser from nextafter, never smaller
        assert bound<=r['cert'],(m,bound,r['cert'])
        wc.append(bound);best=max(best,bound)
    lower=max(SL);den=n*Q;assert lower>=rec['lb_single'] and best<=rec['ub']
    out=dict(n=n,D_sha=hashlib.sha256(D.tobytes()).hexdigest(),den=den,upper=best,lower=lower,gap=(best-lower)/den,upper_value=best/den,lower_value=lower/den,profile_count=len(wc),largest_profile=int(np.argmax(wc)+1),singleton_idx=int(np.argmax(SL)),checks=len(wc),time=time.perf_counter()-t0)
    json.dump(out,open('digits_independent_replay.json','w'),indent=2);print(out,flush=True)
if __name__=='__main__':main()
