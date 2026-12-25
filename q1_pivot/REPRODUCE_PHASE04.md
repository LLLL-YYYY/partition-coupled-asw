# Reproduction (research checkpoint)
Python 3.12.16, Linux x86_64; GCC supporting signed __int128, NumPy longdouble significand >=64 bits for vectorized interval kernels. Python arbitrary-integer replay uses exact ratios independent of extended precision.
1. Create clean venv, install requirements_phase04.txt. Clone author repo https://github.com/hugo-strang/silhouette-upper-bound ; checkout 4cf229ca92e1bbe72b14ee00043f57b468afb1fc into silhouette_author; export PYTHONPATH="$PWD/silhouette_author" (also add "$PWD/deps" if dependencies installed there). Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1. 
2. Original public data: python acquire_data.py; python independent_acquire.py, verify archive hashes in SOURCE_DATA_MANIFEST.json, INDEPENDENT_SOURCE_MANIFEST.json. Original repo notebook preprocessing is implemented in original_protocol.py; known paper-vs-notebook row/dim details in PHASE03_REPORT_CN.md.
3. ALOI: obtain exactly two official gz files from https://zenodo.org/records/6355684 (license CC BY 4.0). Download UI verified when direct HTTP access 403; save into aloi_data with original names. Check both official MD5 and SHA256 in ALOI_SOURCE_MANIFEST.json. Use python aloi_phase04.py 5x5x5 and 14x6x6; small groups matched original author notebook exactly for ASW to reported precision, exact D hash retained. Replay python aloi_pair_replay04.py VIEW. Data not redistributed.
4. Compile exact kernels:
   g++ -O3 -shared -fPIC hull_exact.cpp -o hull_exact.so
   g++ -O3 -shared -fPIC aloi_hull_fast.cpp -o aloi_hull_fast.so
   g++ -O3 -shared -fPIC hist_band04.cpp -o hist_band_lib04.so
   python aloi_fast_stream04.py check ; python hist_band04.py check
5. Original fixed, unrestricted, macro, spectral, sweep, independent and synthetic scripts/logs documented in PHASE02/03 reports. Run python replay_unrestricted_phase04.py NAME and python replay_sweep04.py NAME on all original eight, python strict_dominance04.py NAME (append ind for independent dataset names). Check outputs complete, matrix hashes identical and strict margins >0. 
6. Feasible-count diagnostic: python count_pruning04.py NAME for reference datasets where PAMSIL completed, preserves original q.
8. Histogram smaller panel: python hist_band04.py NAME and python replay_hist04.py NAME. Ratio is method bound-only runtime vs author on same already available matrix; other jobs should be stopped and repeats repeated in isolation.
