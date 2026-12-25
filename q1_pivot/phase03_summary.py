import numpy as np,json,glob
def panel_bootstrap(values,seed=20261225):
 a=np.asarray(values);rng=np.random.default_rng(seed);z=a[rng.integers(0,len(a),(10000,len(a)))].mean(1)
 return dict(n=len(a),mean=float(a.mean()),ci95=np.quantile(z,[.025,.975]).tolist(),sign_test_p_two_sided=2**(1-len(a)) if np.all(a>0) else None)
ind=[];ig=[]
for f in sorted(glob.glob('independent_*.json')):
 d=json.load(open(f))
 if 'results' not in d:continue
 r=d['results']
 ind.append(np.mean([(x['old']-x['cert'])/x['old'] for x in r]));ig.append(np.mean([(x['old']-x['cert'])/(x['old']-x['lb']) for x in r]))
ori=[];ur=[];details=[]
for name in 'ceramic wine wdbc customers heart dermatology rna optdigits'.split():
 r=json.load(open('original_'+name+'.json'));c=json.load(open('largest_cert_'+name+'.json'));k=r['k'];v=c['ub_value']
 p=json.load(open('size_pair_'+name+'_'+str(k)+'.json'));u=json.load(open('size_pair_'+name+'_0.json'))
 v=min(v,p['upper_value'])
 if name=='ceramic':v=min(v,json.load(open('ceramic_conflict_cert.json'))['ub_value'])
 if k==2:
  v=min(v,r['restricted_cert'],json.load(open('spectral_cert_'+name+'.json'))['ub_value'])
 ori.append((r['author_ubm']-v)/r['author_ubm']);ur.append((r['author_ub']-u['upper_value'])/r['author_ub'])
 details.append(dict(name=name,k=k,q=r['ref_min'],author=r['author_ubm'],strongest_independent=r['largest_m']['old'],new=v,unrestricted_author=r['author_ub'],unrestricted_new=u['upper_value'],lb=r.get('pamsil_asw')))
sweeps=[]
for f in sorted(glob.glob('sweep_*.json')):
 r=json.load(open(f))['results'];sweeps.append(np.mean([(x['author']-x['cert'])/x['author'] for x in r]))
out=dict(independent_relative=panel_bootstrap(ind),independent_feasible_gap=panel_bootstrap(ig),original_relative=panel_bootstrap(ori),unrestricted_relative=panel_bootstrap(ur),sweep_relative=panel_bootstrap(sweeps),original=details)
json.dump(out,open('phase03_summary.json','w'),indent=2); print(json.dumps(out,indent=2))
