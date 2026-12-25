# Phase06 reproduction
First restore Phase05 code/manifests and full ALOI exact witnesses following REPRODUCE_PHASE04.md and REPRODUCE_PHASE05.md. The main package excludes raw external data and generated large block archives; official source IDs/hashes supplied.
Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Dependencies requirements_phase04.txt. Compile:
`g++ -O3 -march=native -fopenmp-simd -fPIC -shared exact_cityblock05.cpp -o exact_cityblock_lib05.so`
`g++ -O3 -shared -fPIC pair_coupled06.cpp -o pair_coupled06_lib.so`
`g++ -O3 -shared -fPIC pair_analytic06.cpp -o pair_analytic06_lib.so`
`g++ -O3 -std=c++17 -shared -fPIC sparse_pair40k05.cpp -o sparse_pair40k_lib05.so`
Tests: python pair_coupled06.py check; python check_pair06_q1.py; python pair_analytic06.py; python check_pair_analytic06_q1.py; python check_triad06.py.
Full ALOI: for VIEW in 5x5x5 14x6x6, run python pair_coupled06.py VIEW; then python fractional_pair06.py VIEW 2 and 1; python analytic_fractional06.py VIEW 2 and 1. Regenerates all 625 row-profile blocks with exact source SHA, neighbor union, whole n objective, integer matching weights and active-edge replays. Independent sample: python replay_pair_coupled06.py VIEW (SciPy full blocks, prior pair branch ablation); python replay_analytic06.py VIEW (sampled source rows and weighted exact aggregate).
Original and additional panels: mkdir -p independent_data; preserve the archived INDEPENDENT_SOURCE_MANIFEST_PHASE05.json, run python independent_acquire.py and python acquire_data.py; source archive hashes and D SHA must match. python small_panel06.py; python small_analytic_panel06.py. New sources: python fresh_panel06.py; python triad06.py; python triad_fresh06.py. These store every source hash and result including Car pair tie and Votes relative triad weakness. 

