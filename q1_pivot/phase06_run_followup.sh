#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for view in 5x5x5 14x6x6; do
  while [ ! -s pair_coupled06_${view}.json ];do sleep 5;done
  python -u fractional_pair06.py "$view" 2 > "fractional_pair06_${view}_q2.log" 2>&1
  python -u fractional_pair06.py "$view" 1 > "fractional_pair06_${view}_q1.log" 2>&1
done
