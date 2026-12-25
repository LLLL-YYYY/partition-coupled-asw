"""Unrestricted count certificate via largest size and closest excluded witness.

For actual largest size L<=B and own size s>=2, the nearest outside
point is no farther than the s-th ranked off-diagonal distance.
Its alternative cluster has size <=r=min(B,n-s); use upper mean of
that point plus r-1 globally largest distances, and take min with
standard independent row bound. Valid with duplicate/zero rows.
"""
import numpy as np,json,time,hashlib,sys
from scipy.spatial.distance import pdist,squareform
from original_protocol import load,ref
from cross_mass_cert import Q,ratio_grid,top_int

def cert(D,q,prev):
 n=len(D);st=time.perf_counter()
 lo=np.floor(np.ldexp(D,24)).astype(np.int64);hi=np.ceil(np.ldexp(D,24)).astype(np.int64)
 assert n*n*max(1.,D.max())*2.**24<2.**60
 sl=np.sort(lo,axis=1);sh=np.sort(hi,axis=1)
 pl=sl.cumsum(1);ph=sh.cumsum(1);th=ph[:,-1]
 del sl,lo,hi
 prior={r['m']:r['ub'] for r in prev['rows']}
 # predetermined block caps; n-q max
 caps=sorted({min(n-q,b) for b in [*range(2,33),*[int(32*1.25**i) for i in range(1,35)],n-q] if b>=q})
 rows=[];Llast=q-1
 if q==1:rows.append(dict(L=1,B=1,ub=0));Llast=1
 for B in caps:
  if B<=Llast:continue
  ss=np.arange(2,B+1,dtype=np.int64)
  r=np.minimum(B,n-ss);t=ss-1
  a=pl[:,ss-1]*r
  b=(sh[:,ss]+th[:,None]-ph[:,n-r])*t
  w=ratio_grid(b-a,np.maximum(a,b),True)
  a0=pl[:,ss-1]*(n-ss);b0=(th[:,None]-ph[:,ss-1])*t
  w=np.minimum(w,ratio_grid(b0-a0,np.maximum(a0,b0),True))
  U=np.c_[np.zeros(n,dtype=np.int64),w]
  pref=np.maximum.accumulate(U[:,q-1:],axis=1)
  for L in range(Llast+1,B+1):
   m=n-L;cap=min(L,m)
   if cap<q:continue
   bb=U[:,L-1];a=pref[:,cap-q]
   v=int(bb.sum())+top_int(a-bb,m)
   rows.append(dict(L=L,B=B,capacity=v,ub=min(v,prior[m])))
  Llast=B
 assert [z['L'] for z in rows]==list(range(q,n-q+1))
 ub=max(x['ub'] for x in rows);den=n*Q
 return dict(n=n,q=q,den=den,ub=ub,ub_value=ub/den,secs=time.perf_counter()-st,max_L=max(rows,key=lambda x:x['ub'])['L'],rows=rows)

if __name__=='__main__':
 name=sys.argv[1];X,metric=load(name);D=squareform(pdist(X,metric=metric));h=hashlib.sha256(D.tobytes()).hexdigest();base=json.load(open('original_'+name+'.json'));assert h==base['D_sha']
 for q in (1,ref[name][1]):
  f=json.load(open(f'unknown_largest_{name}_{q}.json'));a=cert(D,q,f);a['D_sha']=h
  json.dump(a,open(f'nearest_other_{name}_{q}.json','w'),indent=2)
  print(name,q,a['ub_value'],a['max_L'],a['secs'],base['author_ub' if q==1 else 'author_ubm'],flush=True)
