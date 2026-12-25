"""Compute observed paired source-to-bound timings for 32 predefined blocks.
Includes amortized global scalar-price search; common setup charged to ours.
Full matrix certificate is independently verified, timing sample not extrapolated."""
import json,sys,numpy as np
from pathlib import Path
for view in ('5x5x5','14x6x6'):
 p=Path(f'aloi_hist_accel_{view}.json');rpath=Path(f'aloi_hist_accel_replay_{view}.json')
 if not p.exists() or not rpath.exists():continue
 m=json.loads(p.read_text());rr=json.loads(rpath.read_text());assert rr['integer_upper']==m['ub']
 path=Path(m['blocks_folder']);N=(m['n']+63)//64;sample=m['paired_distance_sample_blocks'];assert len(sample)==32
 base=[];ours=[];d0=[];d1=[]
 overhead=(m['price_seconds']+m['setup_seconds'])/N
 for bi in sample:
  z=np.load(path/f'block_{bi*64:05d}.npz');assert float(z['ref_cd_seconds'])>0
  base.append(float(z['ref_cd_seconds'])+float(z['base_seconds']))
  ours.append(float(z['cd_seconds'])+float(z['hist_seconds'])+overhead)
  d0.append(float(z['ref_cd_seconds']));d1.append(float(z['cd_seconds']))
 o=dict(view=view,n=m['n'],d=m['d'],sampled_blocks=len(sample),source_distance_paired_ratio=sum(d1)/sum(d0),
        sample_original_pipeline_seconds=sum(base),sample_new_pipeline_seconds=sum(ours),sample_pipeline_ratio=sum(ours)/sum(base),
        sample_median_block_ratio=float(np.median(np.array(ours)/np.array(base))),sample_original_block_seconds=base,sample_new_block_seconds=ours,
        full_bound_only_ratio=m['speed_ratio'],full_shared_fast_distance_seconds=m['shared_distance_seconds'],
        full_common_distance_total_ratio=m['total_with_distance_ratio'],price_seconds=m['price_seconds'],setup_seconds=m['setup_seconds'],
        warning='32-block paired source-to-bound timings only; full original source-to-bound time is not measured or extrapolated. Setup and final price are amortized over 625 blocks.')
 json.dump(o,open(f'aloi_accel_paired_summary_{view}.json','w'),indent=2);print({k:v for k,v in o.items()if not isinstance(v,list)})
