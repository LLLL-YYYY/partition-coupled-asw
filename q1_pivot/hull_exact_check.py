from fractions import Fraction as F
import numpy as np,json
from streaming_count import lib,integer_eval,Q
def main():
 rng=np.random.default_rng(53377);tests=0;bad=[];lines=0
 for rep in range(200):
  n=int(rng.integers(2,200));q=int(rng.integers(1,20));rows=10
  u=rng.integers(-Q,Q+1,size=(rows,n),dtype=np.int32)
  ss=np.empty_like(u);uu=np.empty_like(u);lens=np.empty(rows,dtype=np.int32)
  lib.hulls(u,rows,n,q,ss,uu,lens)
  m=np.arange(n)[None,:]<lens[:,None];S=ss[m];U=uu[m];ptr=np.r_[0,np.cumsum(lens,dtype=np.int64)]
  lines+=int(lens.sum())
  for L in [0,1,-1,2**40,-2**40]+rng.integers(-10*Q,10*Q,size=20).tolist():
   exact=sum(max(int(a)-int(L)//s for s,a in zip(range(q,q+n),row)) for row in u)
   g=int(integer_eval(S,U,ptr,int(L)))
   if exact!=g:bad.append((rep,L,exact,g))
   tests+=rows
 print(dict(checks=tests,retained_lines=lines,bad=len(bad)),flush=True);json.dump(dict(checks=tests,retained_lines=lines,bad=bad),open('hull_exact_check.json','w'));assert not bad
if __name__=='__main__':main()
