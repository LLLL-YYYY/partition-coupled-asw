from fractions import Fraction as F
from collections import Counter
import numpy as np,json
from size_pair_cert import run
from exact_checks import partitions
def score(D,z):
 n=len(z);v=[]
 for i in range(n):
  s=[D[i][j] for j in range(n) if i!=j and z[j]==z[i]]
  if not s:v.append(F(0));continue
  a=sum(s)/len(s);b=min(sum(D[i][j] for j in range(n) if z[j]==c)/sum(x==c for x in z) for c in set(z)-{z[i]})
  v.append((b-a)/max(a,b) if max(a,b) else F(0))
 return sum(v)/n
def main():
 rng=np.random.default_rng(2871);bad=[];checks=Counter()
 for rep in range(70):
  n=int(rng.integers(4,9));D=rng.random((n,n));D=np.triu(D,1);D+=D.T
  if rep%4==0:D[0,:]=D[:,0]=0
  if rep%5==0:D*=2.**-30
  d=[[F.from_float(float(x)) for x in row] for row in D]
  vals={};specs=[(0,1),(0,2),(2,1),(2,2),(3,1)]
  for k,q in specs:
   if (k or 2)*q>n:continue
   c=run(D,q,k);vals[k,q]=F(c['upper'],c['den'])
  for z in partitions(n):
   k=len(set(z))
   if k<2:continue
   s=score(d,z);m=min(Counter(z).values())
   for (a,b),u in vals.items():
    if (not a or a==k) and m>=b:
     checks['unrestricted' if not a else 'fixed']+=1
     if s>u:bad.append((rep,z,a,b,str(s),str(u)))
 print(dict(checks=checks,bad=len(bad)));json.dump(dict(checks=checks,bad=bad),open('size_pair_exact_check.json','w'));assert not bad
if __name__=='__main__':main()
