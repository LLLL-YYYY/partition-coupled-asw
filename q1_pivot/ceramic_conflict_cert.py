"""Exact dyadic-grid reciprocal/transitive certificate for 44+44 Ceramic.
Independent of numerical LP: greedy disjoint conflict packing, exact integer weights.
"""
from fractions import Fraction as F
import numpy as np,json,time,itertools,hashlib
from scipy.spatial.distance import pdist,squareform
from original_protocol import load
Q=1<<30
def up(a,b):
    # balanced equal-size profile: a=sum within /43, b=sum outside /44
    aa=a*44;bb=b*43;den=max(aa,bb)
    return -(-((bb-aa)*Q)//den) if den else 0
def main():
    D=squareform(pdist(load('ceramic')[0],metric='cityblock'));n=len(D);assert n==88
    lo=[];hi=[]
    for row in D:
        L=[];H=[]
        for x in row:
            a,b=float(x).as_integer_ratio();a*=1<<24;L.append(a//b);H.append(-(-a//b))
        lo.append(L);hi.append(H)
    U=[];reg={};prefs=[]
    for i in range(n):
        others=[j for j in range(n) if j!=i]
        # unconstrained pointwise within lower and outside upper.
        a=sum(sorted(lo[i][j] for j in others)[:43]);b=sum(sorted((hi[i][j] for j in others),reverse=True)[:44])
        u=up(a,b);U.append(u)
        pref=set(sorted(others,key=lambda j:(lo[i][j],j))[:43]);prefs.append(pref)
        for j in others:
            rem=[v for v in others if v!=j]
            # force opposite desired relation. If j was preferred inside, force outside.
            if j in pref:
                al=sum(sorted(lo[i][v] for v in rem)[:43])
                bh=hi[i][j]+sum(sorted((hi[i][v] for v in rem),reverse=True)[:43])
            else:
                al=lo[i][j]+sum(sorted(lo[i][v] for v in rem)[:42])
                bh=sum(sorted((hi[i][v] for v in rem),reverse=True)[:44])
            reg[i,j]=max(0,u-up(al,bh))
    e=[]
    for i,j in itertools.combinations(range(n),2):
        if (j in prefs[i])!=(i in prefs[j]):
            d=min(reg[i,j],reg[j,i])
            if d>0:e.append((d,(i,j)))
    for i,j,k in itertools.combinations(range(n),3):
        ij=(j in prefs[i],i in prefs[j]);ik=(k in prefs[i],i in prefs[k]);jk=(k in prefs[j],j in prefs[k])
        if all(a==b for a,b in [ij,ik,jk]) and sum([ij[0],ik[0],jk[0]])==2:
            d=min(reg[i,j]+reg[j,i],reg[i,k]+reg[k,i],reg[j,k]+reg[k,j])
            if d>0:e.append((d,(i,j,k)))
    e.sort(reverse=True);used=set();sel=[];pen=0
    for d,S in e:
        if not used.intersection(S):used.update(S);pen+=d;sel.append((d,S))
    ub=sum(U)-pen;den=n*Q
    r=dict(n=n,den=den,ind=sum(U),ub=ub,ub_value=ub/den,loss=pen/den,edges=len(e),selected=sel,D_sha=hashlib.sha256(D.tobytes()).hexdigest())
    json.dump(r,open('ceramic_conflict_cert.json','w'),indent=2);print({k:v for k,v in r.items() if k!='selected'},flush=True)
if __name__=='__main__':main()
