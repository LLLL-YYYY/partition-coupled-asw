import json, numpy as np
from pathlib import Path
def rd(name):return json.loads(Path(name).read_text())
s=rd('small_panel06.json');a=rd('small_analytic_panel06.json');assert len(s)==len(a)==28
for x,y in zip(s,a):
    assert (x['name'],x['q'],x['D_sha'])==(y['name'],y['q'],y['D_sha'])
    # stronger component-wise edge ceiling but greedy matching may not be monotone; take certificate min if needed
    y['amgm']=x['upper'];y['composite']=min(y['upper'],x['upper'],y['previous'] if y['previous'] is not None else float('inf'))
def panel(t):
    return dict(n=len(t),standalone_strict=sum(x['strict'] for x in t),mean_standalone_rel=float(np.mean([x['rel'] for x in t])),composite_strict=sum(x['composite']<x['reference_lower'] for x in t),mean_composite_rel=float(np.mean([(x['reference_lower']-x['composite'])/x['reference_lower'] for x in t])),improved_prior=sum(x['previous'] is not None and x['composite']<x['previous'] for x in t),vs_amgm_wins=sum(x['upper']<x['amgm'] for x in t),vs_amgm_ties=sum(x['upper']==x['amgm'] for x in t),vs_amgm_losses=sum(x['upper']>x['amgm'] for x in t))
groups={k:panel(v) for k,v in [('ind_q1',a[:12:2]),('ind_q2',a[1:12:2]),('orig_q1',a[12::2]),('orig_qref',a[13::2])]}
large=[]
for v,dim in [('5x5x5',125),('14x6x6',504)]:
 for q in [1,2]:
  f=rd(f'fractional_pair06_{v}_q{q}.json');g=rd(f'analytic_pair06_{v}_q{q}.json')
  assert f['upper_num']>=g['upper_num'] and g['strict_abs']>0
  large.append(dict(dim=dim,q=q,ref=g['old_lower'],amgm_greedy=f['greedy'],amgm_fraction=f['fractional'],analytic_greedy=g['greedy'],analytic_fraction=g['fractional'],rel=g['strict_rel'],active=g['active'],half_edges=g['half_edges'],vertices=g['vertices']))
out=dict(panels=groups,large=large,small=a)
json.dump(out,open('phase06_aggregate.json','w'),indent=2)
print(json.dumps({'panels':groups,'large':large},indent=2))
