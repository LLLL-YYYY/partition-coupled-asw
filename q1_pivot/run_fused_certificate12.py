"""Run the exact-grid unrestricted ASW ceiling on a user-supplied dissimilarity matrix.
The input is a finite, symmetric n-by-n binary64 .npy (n>=4) with zero diagonal.
Example: python run_fused_certificate12.py matrix.npy --min-size 2 --output certificate.json
This computes a ceiling over partitions, not clustering labels or semantic accuracy.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from fused_pair12 import certificate
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('matrix',type=Path);p.add_argument('--min-size',type=int,default=1)
    p.add_argument('--neighbors',type=int,default=12);p.add_argument('--legacy-rounding',action='store_true',help='Reproduce prior small-panel nextafter rounding instead of exact quotient rounding.')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--witness',type=Path)
    a=p.parse_args()
    D=np.load(a.matrix,allow_pickle=False)
    if D.dtype!=np.float64:raise ValueError('Supply the intended dissimilarities explicitly as binary64')
    D=np.ascontiguousarray(D)
    if D.ndim!=2 or D.shape[0]!=D.shape[1] or len(D)<4:raise ValueError('Provide a square n>=4 matrix')
    if not 1<=a.min_size<=len(D)//2 or a.neighbors<1:raise ValueError('Invalid minimum size or number of candidate neighbors')
    info,detail=certificate(D,a.min_size,detail=True,replay=True,exact=not a.legacy_rounding,neighbors=a.neighbors)
    ls,rs,P,E,dl,dh,out,w,G=detail
    info.update(n=len(D),q=a.min_size,cluster_count=None,neighbors=a.neighbors,legacy_rounding=a.legacy_rounding,matrix_sha256=hashlib.sha256(D.tobytes()).hexdigest(),certified_upper=info['upper_num']/info['den'],reference_lower=info['reference_lower_num']/info['den'],strict_reference=info['upper_num']<info['reference_lower_num'])
    a.output.write_text(json.dumps(info,indent=2)+'\n')
    if a.witness:np.savez_compressed(a.witness,ls=ls,rs=rs,P=P['P'],V=P['V'],F=P['F'],amin=P['a'],u=P['u'],lower=P['l'],edges=E,dl=dl,dh=dh,out=out,weights=w)
    print(json.dumps(info,indent=2))
if __name__=='__main__':main()
