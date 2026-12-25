"""Prespecified candidate-degree sensitivity, no tuning or changes to the primary K=12.
All fourteen public matrices, unrestricted count and q=1, greedy certificate.
"""
from pathlib import Path
import json,time,hashlib,numpy as np
from scipy.spatial.distance import pdist,squareform
from small_analytic_panel06 import orig,ind
from fused_pair12 import certificate
def run():
 r=[]
 # Prespecified grid; q=1 on all original and additional public data.
 ks=[4,8,12,16,24]
 prior=[p for p in json.load(open('small_analytic_panel06.json')) if p['q']==1]
 originals=set('ceramic wine wdbc customers heart dermatology rna optdigits'.split())
 warm=np.abs(np.arange(8)[:,None]-np.arange(8)[None,:]).astype(float);certificate(warm,1)
 for row in prior:
    name=row['name'];X,metric=orig(name) if name in originals else (ind(name),'euclidean')
    D=squareform(pdist(X,metric=metric));assert hashlib.sha256(D.tobytes()).hexdigest()==row['D_sha'];res=[]
    for k in ks:
      times=[];last=None
      for rep in range(3):
        last=certificate(D,1,neighbors=k,replay=(rep==0));times.append(last['seconds'])
      ref=last['reference_lower_num'];ub=last['upper_num']
      assert last['reference_upper_num']==row['reference_upper_num'] and ref==row['reference_lower_num']
      if k==12:assert ub==row['upper_num'] and last['edges']==row['edges']
      res.append(dict(k=k,edges=last['edges'],selected=last['selected'],upper_num=ub,den=last['den'],reduction=(ref-ub)/ref,strict=ub<ref,times=times,median_sec=float(np.median(times))))
    r.append(dict(name=name,n=len(D),D_sha=row['D_sha'],reference_lower_num=row['reference_lower_num'],records=res));print(name,[(x['k'],round(x['reduction']*100,3)) for x in res],flush=True)
 summary=[]
 for k in ks:
    vals=[next(x for x in row['records'] if x['k']==k) for row in r]
    summary.append(dict(k=k,mean_relative=float(np.mean([v['reduction'] for v in vals])),strict=sum(v['strict'] for v in vals),median_time=float(np.median([v['median_sec'] for v in vals])),total_edges=sum(v['edges'] for v in vals)))
 Path('fused12_sensitivity.json').write_text(json.dumps(dict(primary_k=12,rows=r,summary=summary),indent=2));print('SUMMARY',summary,flush=True)
if __name__=='__main__':run()
