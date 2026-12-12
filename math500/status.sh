#!/bin/bash
# One-screen progress summary for the MATH-500 runs (safe to run on the agent node).
cd "${PROJ:?set PROJ to the project directory}" || exit 1
OUT=outputs/math500
total=0
printf "%-13s %5s\n" config done
for c in fullkv rkv_1024 snapkv_1024 rkv_512 snapkv_512 rkv_2048 snapkv_2048 rkv_1536 snapkv_1536; do
    n=$(ls "$OUT/$c" 2>/dev/null | grep -c '^[0-9]*\.jsonl$')
    total=$((total + n))
    printf "%-13s %5d/500\n" "$c" "$n"
done
echo "total $total/4500"
echo "items done in the last hour: $(find $OUT -name '[0-9]*.jsonl' -mmin -60 | wc -l)"
echo "in progress (claims): $(find $OUT/claims -name '*.lock' -mmin -10 2>/dev/null | wc -l)"
echo "--- jobs"
squeue -u "$USER" -h -o "%j|%T|%a" | grep -v agent | sort | uniq -c
echo "--- preempt/requeue restarts: $(grep -h 'restart=[1-9]' slurm_logs/rkv-*.out 2>/dev/null | wc -l)"
echo "--- OOM: crashed workers $(grep -l "CUDA out of memory" slurm_logs/rkv-gen_*.log 2>/dev/null | wc -l), clean OOM exits $(grep -h "CUDA OOM, released" slurm_logs/rkv-gen_*.log 2>/dev/null | wc -l)"
echo "--- logs with other errors:"
grep -L "CUDA out of memory" $(grep -l -E "Traceback|Error:" slurm_logs/rkv-gen_*.log slurm_logs/rkv-fullkv_*.out 2>/dev/null) </dev/null 2>/dev/null | head -5
echo "--- fullkv chunks:"
grep -h "\] chunk [0-9]" slurm_logs/rkv-fullkv_*.out 2>/dev/null | tail -2
