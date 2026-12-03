#!/bin/bash
# Memory / max-batch suite (experiment E). Usage: memory_suite.sh <cap_gb>
#   H200: cap 80 (the proposal's controlled limit). Ada fallback: cap 30.
set -u
CAP=${1:-80}
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
MB="$PY rkv_exp/memory_bench.py search --cap_gb $CAP"
if [ "$CAP" -ge 60 ]; then
  FIT_FULL="1 4 8 16";   FIT_RKV="1 32 128"; FIT_RKV_OFF="1 16 64"
else
  FIT_FULL="1 2 4";      FIT_RKV="1 16 48";  FIT_RKV_OFF="1 8 24"
fi
# 1-2. FullKV: memory grows with length, so every trial runs the full length
$MB --method fullkv --gen_len 8192  --fit $FIT_FULL
$MB --method fullkv --gen_len 16384 --fit $FIT_FULL
# 3. R-KV@1024 as used in our accuracy runs (batch-chunked redundancy, identical output).
#    Memory plateaus once the cache reaches budget+buffer (1152), so probe 3000 steps,
#    then confirm the max batch once at the full 16K length.
$MB --method rkv --budget 1024 --gen_len 16384 --probe_steps 3000 --sim_chunk 2 --fit $FIT_RKV --final_full
# 4. R-KV@1024 with the official, unchunked redundancy computation (its n x n temporaries)
$MB --method rkv --budget 1024 --gen_len 16384 --probe_steps 3000 --sim_chunk 0 --fit $FIT_RKV_OFF
echo MEMORY_SUITE_DONE
