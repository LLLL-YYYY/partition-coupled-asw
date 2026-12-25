# Partition-coupled ASW: reproducibility materials

This repository contains research code, public-data source identifiers, experimental logs, exact integer certificates, and timing measurements for upper bounds on the maximum average silhouette width (ASW) of a supplied dissimilarity matrix. It does not contain an unpublished manuscript or imply that a journal has accepted the study.

## Scope

The methods bound the maximum ordinary ASW over admissible partitions. A tighter upper bound is not a claim of better clustering accuracy. The published numerical reference is Sträng and Dinh (Pattern Recognition, 2026), [An upper bound on the silhouette evaluation metric for clustering](https://doi.org/10.1016/j.patcog.2026.113402). Its source repository is [silhouette-upper-bound](https://github.com/hugo-strang/silhouette-upper-bound), pinned to commit `4cf229ca92e1bbe72b14ee00043f57b468afb1fc`. Third-party software and datasets retain their respective licenses; the original study code is not assigned a new license in this repository without its authors' confirmation.

## Reproduce the current implementation

Work in `q1_pivot/` on x86-64 Linux with Python, the dependencies in `requirements_phase04.txt`, and a C++17 compiler supporting signed 128-bit integers. See the `REPRODUCE_EFFICIENCY12.md` and older technical reproduction guides for exact data hashes and setup. Obtain the reference checkout identified above and add it to PYTHONPATH when running reference comparisons.

```bash
cd q1_pivot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
g++ -O3 -march=native -std=c++17 -fPIC -shared fused_pair12.cpp -o fused_pair12_lib.so
g++ -O3 -march=native -std=c++17 -fPIC -shared split_pointwise12.cpp -o split_pointwise12_lib.so
g++ -O3 -march=native -fopenmp-simd -shared -fPIC exact_cityblock05.cpp -o exact_cityblock_lib05.so
g++ -O3 -shared -fPIC pair_analytic06.cpp -o pair_analytic06_lib.so
g++ -O3 -shared -fPIC pair_coupled06.cpp -o pair_coupled06_lib.so
g++ -O3 -std=c++17 -shared -fPIC sparse_pair40k05.cpp -o sparse_pair40k_lib05.so
python run_fused_certificate12.py fused12_cli_smoke_matrix.npy --min-size 2 --output certificate.json
python verify_fused12.py stress
python exact_fused12_check.py
```

For same-protocol public data, acquire the source archives using the documented SHA-256 manifests. Run `verify_fused12.py bench` for the paired 28 configurations, and `fused12_sensitivity.py` for the 70 candidate-degree configurations. See `fused12_large.py` for the streaming ALOI pipeline. The original ALOI features and earlier exact source witnesses have independent archive SHA-256 identifiers in the reproduction documents. The new witness arrays store the fused reconstruction results; source features must come from the documented public data source or the exact archived witness.

## Selected result records

- `q1_pivot/fused12_bench.json`: 28 paired same-matrix timing and exact integer result checks.
- `q1_pivot/fused12_stress.json`, `fused12_exact_stress.json`: exact oracle and independent parity checks.
- `q1_pivot/fused12_sensitivity.json`: fixed candidate-degree grid across 14 matrices.
- `q1_pivot/fused12_large_5x5x5.json` and `fused12_large_14x6x6.json`: two full 40,000-point recomputations, each with 625 identical distance-block hashes.
- `q1_pivot/fused12_large_row_audit.json`: checks of all 160,000 upper and lower row numerators, with 42,669 active edge replays.
- `q1_pivot/fused12_large_witness_5x5x5.npz` and `fused12_large_witness_14x6x6.npz`: exact integer witness arrays.

The numerical reference and the certified method have different guarantees and computational costs. Compare bounds of the same objective and admissible partition family; the paired block-profile speedup is not a full-pipeline speedup over the published numerical method.

## Public data

UCI Machine Learning Repository (dataset-specific DOI and source hashes in the manifests) and [ALOI histogram representations](https://doi.org/10.5281/zenodo.6355684). Download data from the source under the applicable license. Raw third-party data are not redistributed here.

