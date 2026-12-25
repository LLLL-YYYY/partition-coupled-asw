"""Compare each of the 40k row numerators against the archived exact-hull rows."""
from pathlib import Path
import json,hashlib,zipfile,io
import numpy as np
def main():
 saved=[]
 for view,fn,sha in [('5x5x5','Pivot_ALOI_125_Exact_Hull_Witness_04.zip','c0b836fa4bc89197215b120e69d1669e6c223d838d1dcfba42538803e925b067'),('14x6x6','ASW_ALOI_504_Exact_Hull_Witness.zip','6769448f85cc8a0f31ca424721540fa76ebbdd15512a65e6441f50b57eca2451')]:
    path=Path('..')/fn
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    assert h.hexdigest()==sha
    result=json.load(open(f'fused12_large_{view}.json'))
    meta=json.load(open(f'aloi_fast_stream_{view}.json'));z=np.load(f'fused12_large_witness_{view}.npz')
    n=result['n'];u=z['u'];l=z['l'];E=z['edges'];w=z['weights'];out=z['out']
    with zipfile.ZipFile(path) as old:
        for j in range(625):
            ix=64*j;name=f'q1_pivot/aloi_blocks_{view}/block_{ix:05d}.npz'
            a=np.load(io.BytesIO(old.read(name)));assert str(a['hash'])==meta['block_hashes'][j]
            assert np.array_equal(a['tot'][:,2],u[ix:ix+64]),(view,j,'upper row mismatch')
            assert np.array_equal(a['tot'][:,3],l[ix:ix+64]),(view,j,'lower row mismatch')
    caps=[0]*n;loss=0
    for i,(a,b) in enumerate(E):
        wi=int(w[i]);assert wi in (0,1,2)
        if wi:caps[int(a)]+=wi;caps[int(b)]+=wi;loss+=wi*int(out[i,2])
    assert max(caps)<=2 and sum(map(int,u))-loss//2==result['new_fractional_num'] and sum(map(int,l))==result['ref_lower_num']
    assert hashlib.sha256(E.tobytes()).hexdigest()==result['edge_hash']
    saved.append(dict(view=view,n=n,source_blocks=625,upper_rows_exact=n,lower_rows_exact=n,weight_capacity=max(caps),active_edges=int((w>0).sum()),upper_num=result['new_fractional_num'],den=result['den'],reference_lower_num=result['ref_lower_num'],all_passed=True,archive_sha256=sha));print(saved[-1],flush=True)
 Path('fused12_large_row_audit.json').write_text(json.dumps(saved,indent=2))
if __name__=='__main__':main()
