from fractions import Fraction as R
from itertools import combinations
import numpy as np
from pair_analytic06 import *
from triad06 import bounds
rng=np.random.default_rng(622026);checks=0;count=0
def parts(rem,q):
 if not rem:yield [];return
 if len(rem)<q:return
 a,*b=rem
 for k in range(q-1,len(rem)):
  for ss in combinations(b,k):
   for tail in parts([x for x in b if x not in ss],q):yield [[a,*ss],*tail]
for q in (1,2):
 for n in range(4,9):
  for _ in range(4):
   a=rng.integers(0,20,(n,n));a=np.triu(a,1);D=(a+a.T).astype(np.float64)
   lo,hi,u,l,ls,rs,p=bounds(D,q);E=np.array(list(combinations(range(n),2)),np.int64);dl=lo[E[:,0],E[:,1]]
   dh=np.array([max(int((hi[i]-lo[j]).max()),int((hi[j]-lo[i]).max())) for i,j in E],np.int64)
   z=coupled(n,ls,rs,p['P'],p['V'],p['F'],u,p['a'],E,dl,dh,0);lookup={tuple(e):x for e,x in zip(E,z)}
   triples=list(combinations(range(n),3));UB=[]
   for i,j,k in triples:
    p1,p2,p3=lookup[i,j],lookup[i,k],lookup[j,k];tops=[]
    for ra,rb,rc in [(0,0,0),(1,1,1),(0,1,1),(1,0,1),(1,1,0)]:
     x,y,z=map(int,(p1[ra],p2[rb],p3[rc]));tops.append(min((x+y+z+1)//2,x+int(u[k]),y+int(u[j]),z+int(u[i]),int(u[i]+u[j]+u[k])))
    UB.append(max(tops))
   for cl in parts(list(range(n)),q):
    if len(cl)<2:continue
    ids={x:i for i,g in enumerate(cl) for x in g};v=[]
    for i in range(n):
     g=cl[ids[i]]
     if len(g)==1:v.append(R(0));continue
     a=R(sum(int(D[i,x]) for x in g),len(g)-1);b=min(R(sum(int(D[i,x]) for x in h),len(h)) for idx,h in enumerate(cl) if idx!=ids[i])
     v.append((b-a)/max(a,b) if max(a,b) else R(0))
    for (i,j,k),z in zip(triples,UB):
     assert (v[i]+v[j]+v[k])*Q<=z
     checks+=1
    count+=1
print('PASS',count,'partitions',checks,'triplet ceilings')
