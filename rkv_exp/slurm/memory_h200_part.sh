#!/bin/bash
# Experiment E on H200 with an 80 GB cap, split into parts that can run in parallel (one H200 each).
# A search whose SUMMARY is already in results.jsonl is skipped, so a preempted job can be rerun.
#   part 1: FullKV 8K, R-KV@1024 8K   part 2: FullKV 16K
#   part 3: R-KV@1024 16K (chunked redundancy, as in the accuracy runs)
#   part 4: R-KV@1024 16K (official unchunked redundancy)
#   part 5: R-KV with a 10% cache at 8K (budget 819)   part 6: R-KV with a 10% cache at 16K (budget 1638)
#   parts 7-16 (paper Tables 1/3): R-KV fixed 1536 / 3072 and ratio 34% / 54% at 8K and 16K; SnapKV@1024.
#   The probe must run past budget + buffer so the cache reaches its steady size.
set -u
PART=$1; CAP=${2:-80}
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
echo "restart count ${SLURM_RESTART_COUNT:-0}"
done_already() {  # method budget gen_len sim_chunk
  $PY - "$@" "$CAP" "$RKV_ROOT/memory/results.jsonl" <<'PYEOF'
import json, sys
m, b, g, s, cap, f = sys.argv[1:]
b = None if b == "none" else int(b)
try:
    rows = [json.loads(l) for l in open(f) if l.strip()]
except FileNotFoundError:
    rows = []
hit = any(r.get("summary") and r["method"] == m and r.get("budget") == b and r["gen_len"] == int(g)
          and float(r["cap_gb"]) == float(cap) and int(r.get("sim_chunk", 0)) == int(s) for r in rows)
sys.exit(0 if hit else 1)
PYEOF
}
run() {  # method budget gen_len sim_chunk extra-args...
  local m=$1 b=$2 g=$3 s=$4; shift 4
  if done_already "$m" "$b" "$g" "$s"; then echo "skip $m b=$b gen=$g sim_chunk=$s (done)"; return; fi
  local barg=""; [ "$b" != none ] && barg="--budget $b"
  $PY rkv_exp/memory_bench.py search --cap_gb "$CAP" --method "$m" $barg --gen_len "$g" --sim_chunk "$s" "$@"
}
case $PART in
  1) run fullkv none 8192 0 --fit 1 4 8 16
     run rkv 1024 8192 2 --probe_steps 3000 --final_full --fit 1 32 128 ;;
  2) run fullkv none 16384 0 --fit 1 4 8 16 ;;
  3) run rkv 1024 16384 2 --probe_steps 3000 --final_full --fit 1 32 128 ;;
  4) run rkv 1024 16384 0 --probe_steps 3000 --fit 1 16 64 ;;
  5) run rkv 819 8192 2 --probe_steps 3000 --final_full --fit 1 32 128 ;;
  6) run rkv 1638 16384 2 --probe_steps 3000 --final_full --fit 1 32 128 ;;
  7) run rkv 1536 8192 2 --probe_steps 3000 --final_full --fit 1 32 128 ;;
  8) run rkv 1536 16384 2 --probe_steps 3000 --final_full --fit 1 32 128 ;;
  9) run rkv 3072 8192 2 --probe_steps 4500 --final_full --fit 1 16 64 ;;
  10) run rkv 3072 16384 2 --probe_steps 4500 --final_full --fit 1 16 64 ;;
  11) run rkv 2785 8192 2 --probe_steps 4200 --final_full --fit 1 16 64 ;;
  12) run rkv 5570 16384 2 --probe_steps 7000 --final_full --fit 1 8 32 ;;
  13) run rkv 4423 8192 2 --fit 1 8 32 ;;
  14) run rkv 8847 16384 2 --probe_steps 10500 --final_full --fit 1 4 16 ;;
  15) run snapkv 1024 8192 0 --probe_steps 3000 --final_full --fit 1 32 128 ;;
  16) run snapkv 1024 16384 0 --probe_steps 3000 --final_full --fit 1 32 128 ;;
esac
echo "MEMORY_PART_${PART}_DONE"
