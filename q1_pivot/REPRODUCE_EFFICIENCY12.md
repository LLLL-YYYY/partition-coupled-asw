# Efficiency12 reproducibility
Use this document with REPRODUCE_PHASE06.md and REPRODUCE_REVIEW08.md. No original scientific code, data manifest, experiment results, or earlier proofs are deleted. The current implementation is fused_pair12.cpp/.py, with the same pair_analytic06.cpp branch kernel. See FUSED12_PROOF.md for exactness and computational scope.

## Build, small-panel parity, performance
Run from q1_pivot on x86-64 Linux with an available compiler supporting signed __int128 and IEEE binary64/extended-precision long double; the compatibility mode uses LDBL_MANT_DIG >=64. Install the pinned requirements_phase04.txt. Obtain the published reference checkout https://github.com/hugo-strang/silhouette-upper-bound at commit 4cf229ca92e1bbe72b14ee00043f57b468afb1fc and add the checkout root to PYTHONPATH.
Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1.
Compile:
g++ -O3 -march=native -std=c++17 -fPIC -shared fused_pair12.cpp -o fused_pair12_lib.so
g++ -O3 -march=native -std=c++17 -fPIC -shared split_pointwise12.cpp -o split_pointwise12_lib.so
g++ -O3 -march=native -fopenmp-simd -shared -fPIC exact_cityblock05.cpp -o exact_cityblock_lib05.so
g++ -O3 -shared -fPIC pair_analytic06.cpp -o pair_analytic06_lib.so
g++ -O3 -shared -fPIC pair_coupled06.cpp -o pair_coupled06_lib.so
g++ -O3 -std=c++17 -shared -fPIC sparse_pair40k05.cpp -o sparse_pair40k_lib05.so

Acquire original_data and independent_data exactly as Review08; reconstructed D hashes must agree. Run:
python verify_fused12.py stress
python exact_fused12_check.py
python verify_fused12.py bench
For separate-process memory, e.g. python fused12_memory.py segment old and python fused12_memory.py segment new. Repeat for multiple and optdigits.
No JIT warm-up charged in paired timing. The reference numerical bound, original analytic implementation and fused analytic implementation share precisely the input and q. The original and fused arms compute both upper and lower pointwise enclosures and verify packing; Python arbitrary-precision selected-edge replay is outside construction timing. All three arms are run in rotated order three times per configuration. Check the full raw timing data. Timing depends on the machine; frozen certificate integers and row/edge/band comparisons must match.

## Full ALOI source replay
The public Zenodo source archives are listed with hashes in ALOI_SOURCE_MANIFEST.json. The DOI is 10.5281/zenodo.6355684. In this run, the authorized exact prior witness files were restored from the user's saved artifacts because fresh Zenodo retrieval returned HTTP 403. Their full archive SHA256 values were verified:
- Pivot_ALOI_125_Exact_Hull_Witness_04.zip: c0b836fa4bc89197215b120e69d1669e6c223d838d1dcfba42538803e925b067
- ASW_ALOI_504_Exact_Hull_Witness.zip: 6769448f85cc8a0f31ca424721540fa76ebbdd15512a65e6441f50b57eca2451
Extract only q1_pivot/aloi_blocks_5x5x5/X.npy and q1_pivot/aloi_blocks_14x6x6/X.npy to aloi_recovered12/5x5x5/X.npy and aloi_recovered12/14x6x6/X.npy respectively. The script checks the matrix bytes against the original archived X_sha and every regenerated float32 distance block against the original 625 SHA256 values per view. Alternatively run with the source files present in aloi_data/, verifying source archive hash and the exact specified sampling protocol. Do not substitute other variants or resampled matrices.

Run python fused12_large.py 5x5x5 and python fused12_large.py 14x6x6. The full pipeline constructs the exact grid q=2 row bounds, the same neighbor graph, analytic greedy and fractional bounds and integer capacity/edge replay. Separate split-method paired timing uses 32 fixed equally spaced source blocks per view, alternating order. Full run stage times exclude the separate split benchmarking overhead when accounting construction. Split is a purpose-equivalent exact pointwise+old rank profile implementation, not the whole published numerical reference. It does not compute any hull or fixed-count price certificate. Do not advertise the paired block speedup as full original-paper pipeline speedup. Use frozen certificate/edge numerators and hash checks, not visual rounding, to assess parity.

## Standalone use and sensitivity
For an arbitrary finite nonnegative symmetric binary64 matrix in .npy format, n>=4 and zero diagonal, use:
python run_fused_certificate12.py matrix.npy --min-size 2 --neighbors 12 --output certificate.json --witness certificate_witness.npz
The command returns the mathematically certified ceiling over all admissible partitions and checks capacities and selected edges. The default exact quotient mode is independent of the original 80-bit outward compatibility mode. Add --legacy-rounding only to reproduce the previous binary64 grid rounding. Finite inputs that exceed the checked integer range are rejected rather than silently overflowed.
python fused12_sensitivity.py regenerates the fixed candidate-degree sensitivity grid (4,8,12,16,24) across 14 previously specified data matrices at q=1; the original degree 12 remains primary regardless of outcomes. Each configuration is repeated three times; the first selected-edge replay is separate from construction. The guide makes no claim of monotonicity of greedy packing under candidate graph changes.
python audit_fused12_large.py compares every full-matrix exact row numerator to the earlier authorized witness (same source block hashes) and recomputes the active weighted integer certificate with Python arbitrary-precision summation.
