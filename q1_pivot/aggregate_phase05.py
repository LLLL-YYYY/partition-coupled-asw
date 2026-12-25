"""Recompute the reporting figures from frozen certificates, without any
manuscript-derived constants. Distinguish scope, reference denominator,
observational timing, and the number of data matrices vs configurations."""
import json, numpy as np
from pathlib import Path
P=Path('.')
def read(name):return json.loads((P/name).read_text())
def panel(rows,ref,new):
 a=np.array([[r[ref],r[new]] for r in rows],np.float64);d=a[:,0]-a[:,1]
 return dict(configurations=len(a),wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),mean_reference=float(a[:,0].mean()),mean_new=float(a[:,1].mean()),mean_rel_reduction=float((d/a[:,0]).mean()),min_abs_margin=float(d.min()))
names='ceramic wine wdbc customers heart dermatology rna optdigits'.split();inn='seeds glass ionosphere libras segment multiple'.split()
original=read('phase03_summary.json')['original'];a=[]
for n,row in zip(names,original):
 assert n==row['name'];o=read(f'original_{n}.json');p=read(f'unrestricted_q_{n}.json');v=p['final_ub']
 if row['k']==2 and o['n']//o['ref_min']==2:v=min(v,row['new'])
 a.append(dict(name=n,original=o['author_ubm'],new=v))
sweep=[r for n in names for r in read(f'sweep_{n}.json')['results']]
ind=[r for n in inn for r in read(f'independent_{n}.json')['results']]
sm=read('aloi_panel_summary.json')['rows']
large=[]
for view,dim in [('5x5x5',125),('14x6x6',504)]:
 e=read(f'aloi_fast_stream_{view}.json');r=read(f'aloi_large_replay_{view}.json'); assert r['same'] and r['ub']==e['ub'] and e['n']==40000
 d=e['den'];new=dict(view=view,dim=dim,n=e['n'],q=e['q'],k=e['k'],reference_upper_lower=e['old2_lower']/d,reference_upper_upper=e['old2_upper']/d,count_hull=e['ub']/d,count_hull_rel=1-e['ub']/e['old2_lower'],hull_lines=e['hull_lines'],hull_ratio=e['hull_ratio'],candidate_hi=e.get('candidate_hi'),true_legal_hi=e.get('true_legal_hi'))
 x=P/f'aloi_sparse_pair_replay_{view}_48.json'
 if x.exists():
  u=read(f'aloi_sparse_pair_{view}_48.json');v=read(x.name)
  assert v['strict'] and u['strict'] and v['upper_num']==u['upper_num'] and u['k'] is None
  new.update(unrestricted_pair=u['upper'],unrestricted_rel=1-u['upper_num']/e['old2_lower'],unrestricted_abs_margin=(e['old2_lower']-u['upper_num'])/d,unrestricted_pairs=len(u['selected']))
 for pref,lab in [('aloi_hist_stream','hist_initial'),('aloi_hist_accel','hist_guarded')]:
  path=P/f'{pref}_{view}.json';rp=P/(f'aloi_hist_accel_replay_{view}.json' if pref=='aloi_hist_accel' else f'aloi_hist_replay_{view}.json')
  if path.exists() and rp.exists():
   h=read(path.name);v=read(rp.name);assert h['ub']==v['integer_upper'] and v['strict_original'] and h['n']==40000
   new[lab]=dict(upper=h['ub']/d,rel=1-h['ub']/e['old2_lower'],strict_legal_s2=v['strict_legal_s2'],bands=h['bands'],seconds_reference_bound=h['author_bound_seconds'],seconds_new_bound=h['hist_bound_seconds'],shared_distance=h['shared_distance_seconds'],bound_ratio=h['speed_ratio'],total_ratio=h['total_with_distance_ratio'],paired_distance_sample_ratio=h.get('sampled_distance_time_ratio'),paired_distance_sample_blocks=len(h.get('paired_distance_sample_blocks',[])),grid_proof=h.get('grid_proof'))
 large.append(new)
out=dict(original_fixed=panel(original,'author','new'),original_unrestricted_q1=panel(original,'unrestricted_author','unrestricted_new'),original_unrestricted_qref=panel(a,'original','new'),fixed_sweep=panel(sweep,'author','cert'),independent=panel(ind,'old','cert'),aloi_small_fixed=panel(sm,'ref','fixed'),aloi_small_unrestricted=panel(sm,'ref','unrestricted'),full_aloi=large)
json.dump(out,open('phase05_aggregate.json','w'),indent=2);print(json.dumps(out,indent=2))
