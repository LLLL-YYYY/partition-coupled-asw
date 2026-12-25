# Reproduce the review08 additions

1. Run from q1_pivot. Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1. Use the pinned requirements_phase04.txt, 64-bit x86 Linux with numpy.longdouble significand ≥64 bits, C++ compiler supporting signed __int128. Clone https://github.com/hugo-strang/silhouette-upper-bound and check out 4cf229ca92e1bbe72b14ee00043f57b468afb1fc; add that checkout root to PYTHONPATH. Do not use a later branch silently.
2. mkdir -p original_data independent_data; python acquire_data.py; python independent_acquire.py. Compare the independent manifest/archive hashes against the retained INDEPENDENT_SOURCE_MANIFEST_PHASE05.json. Source archives and reconstructed matrix hashes must agree before comparison. Full data hashes retained in unrestricted_runtime08.json and Phase06 logs.
3. g++ -O3 -march=native -fopenmp-simd -fPIC -shared exact_cityblock05.cpp -o exact_cityblock_lib05.so
   g++ -O3 -shared -fPIC pair_analytic06.cpp -o pair_analytic06_lib.so
   g++ -O3 -shared -fPIC pair_coupled06.cpp -o pair_coupled06_lib.so
   g++ -O3 -std=c++17 -shared -fPIC sparse_pair40k05.cpp -o sparse_pair40k_lib05.so
4. python verify_runtime08.py; python audit_whole_certificate08.py. The benchmark includes 28 configurations ×3 (numerical and integer results plus stage timings). Timings vary by machine; proof-critical integers and D hashes must agree. The oracle takes exact Fraction conversion of the supplied binary64 data, enumerates all admissible partitions and independently checks 196 maxima. It uses the certified routine as the result under test, not as the oracle. Both scripts record all cases.
