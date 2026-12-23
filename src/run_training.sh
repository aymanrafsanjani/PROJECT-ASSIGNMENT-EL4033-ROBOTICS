#!/bin/sh
# Trains every model used in the report, two jobs at a time.
cd "$(dirname "$0")" && export OMP_NUM_THREADS=1 && mkdir -p ../logs
for s in 0 1 2; do for k in ds_max mlp ds_sum; do echo "dagger $k $s"; done; echo "bc ds_max $s"; done |
xargs -P 2 -L 1 sh -c 'python3 train.py "$0" --kind "$1" --seed "$2" > ../logs/$0_$1_s$2.log 2>&1'
