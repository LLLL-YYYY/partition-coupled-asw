"""Regenerate the new supplementary timing panel from the measured raw JSON."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent
r=json.loads((root/'unrestricted_runtime08.json').read_text())['records']
assert len(r)==28
lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule',r'Data & $n$ & $q$ & SD (s) & E-G (s) & Replay (s) & Red. (\%) \\ \midrule']
for x in r:
    v=100*x['relative_reduction']
    red='--' if v<=0 else (r'$<0.001$' if v<0.0005 else f'{v:.3f}')
    lines.append(f"{x['name']} & {x['n']} & {x['q']} & {x['author_seconds_median']:.5f} & {x['seconds_median']:.5f} & {x['independent_replay_seconds_median']:.5f} & {red} "+r'\\')
lines.extend([r'\bottomrule',r'\end{tabular}'])
dest=root/'manuscript_review08'/'unrestricted_runtime08.tex'
output='\n'.join(lines)+'\n'
if dest.read_text()!=output:
    raise SystemExit('timing table differs from expected generated table')
print('28 rows match measured JSON exactly')
