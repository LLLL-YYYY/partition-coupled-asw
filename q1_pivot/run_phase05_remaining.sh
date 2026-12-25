#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=deps:silhouette_author OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
# Exact source matrix must be complete before any downstream SHA-checked work.
for j in $(seq 1 240);do
 test -s aloi_fast_stream_14x6x6.json && break
 sleep 3
done
test -s aloi_fast_stream_14x6x6.json
python replay_large04.py 14x6x6 > aloi_large_replay_504.log 2>&1
python sparse_pair40k05.py 14x6x6 48 accel > aloi_sparse_pair_504_48.log 2>&1
# On the chance the 48-anchor certificate has no gain retain outcome and do
# not perform a replay assertion requiring strictness.
python - <<'PY'
import json
r=json.load(open('aloi_sparse_pair_14x6x6_48.json'));print('504 sparse:',r['strict'],r['upper'])
PY
if python -c "import json,sys;sys.exit(0 if json.load(open('aloi_sparse_pair_14x6x6_48.json'))['strict'] else 1)"; then
 python replay_sparse_pair40k05.py 14x6x6 48 > aloi_sparse_pair_replay_504.log 2>&1
fi
# Bound/distance timings are run sequentially after exact workers have completed.
# No other deliberately launched compute process should overlap.
python aloi_hist_accelerated05.py 5x5x5 > aloi_hist_accel_125.log 2>&1
python replay_hist_large05.py 5x5x5 accel > aloi_hist_accel_replay_125.log 2>&1
python aloi_hist_accelerated05.py 14x6x6 > aloi_hist_accel_504.log 2>&1
python replay_hist_large05.py 14x6x6 accel > aloi_hist_accel_replay_504.log 2>&1
for n in ceramic wine wdbc customers heart dermatology rna optdigits; do
 python hist_band04.py "$n"
done > hist_band05_isolated.log 2>&1
echo 'ALL PHASE05 SEQUENTIAL TASKS COMPLETE'
