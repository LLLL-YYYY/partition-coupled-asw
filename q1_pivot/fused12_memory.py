"""Separate-process peak RSS measurement on the three largest previous UCI matrices.
Both exact implementations loaded identically. Includes setup and distance matrix.
"""
import resource,sys,json,time,hashlib
from scipy.spatial.distance import pdist,squareform
from small_analytic_panel06 import orig,ind
from fused_pair12 import certificate as new
from verify_runtime08 import certificate as old
from silhouette_upper_bound import upper_bound
name,arm=sys.argv[1:3]
if name=='optdigits':X,metric=orig(name)
else:X,metric=ind(name),'euclidean'
D=squareform(pdist(X,metric=metric));sha=hashlib.sha256(D.tobytes()).hexdigest()
q=1
before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
t=time.perf_counter()
if arm=='ref':r={'author_value':float(upper_bound(D,m=q))}
else:r=(old if arm=='old' else new)(D,q)
out=dict(name=name,arm=arm,q=q,n=len(D),D_sha=sha,rss_before_kib=before,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,result=r,elapsed=time.perf_counter()-t)
print(json.dumps(out),flush=True)
