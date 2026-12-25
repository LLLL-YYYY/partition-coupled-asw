import time,json,sys,resource,numpy as np
from scipy.spatial.distance import squareform,pdist
from original_protocol import load,ref
from silhouette_upper_bound import upper_bound_samples
from largest_cluster import run
from largest_cert import certify
def main(name):
 X,metric=load(name);D=squareform(pdist(X,metric=metric));k,q,*_=ref[name]
 # warm both author and base numerical functions separately, no JIT cold charged.
 warm=np.array([[0.,1.,2.,3.],[1.,0.,1.,2.],[2.,1.,0.,1.],[3.,2.,1.,0.]])
 upper_bound_samples(warm,m=1);certify(warm,2,1)
 a=[];b=[]
 for j in range(3):
  if j%2: 
   st=time.perf_counter();c=certify(D,k,q);b.append(time.perf_counter()-st)
   st=time.perf_counter();z=upper_bound_samples(D,m=q);a.append(time.perf_counter()-st)
  else:
   st=time.perf_counter();z=upper_bound_samples(D,m=q);a.append(time.perf_counter()-st)
   st=time.perf_counter();c=certify(D,k,q);b.append(time.perf_counter()-st)
 out=dict(name=name,n=len(D),k=k,q=q,author=a,ours=b,author_median=float(np.median(a)),ours_median=float(np.median(b)),ratio=float(np.median(b)/np.median(a)),same_process_peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 json.dump(out,open('runtime_'+name+'.json','w'),indent=2);print(out,flush=True)
if __name__=='__main__':main(sys.argv[1])
