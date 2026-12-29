#!/bin/bash
# Ten runs (seeds 42 to 51) per room, one job each, e.g.: bash pso_submit.sh medium large
# Again after a time-out: the runs continue; a seed whose job is still queued or running is skipped.
# Logs: pso_m_seed42.out, ...; results: data/pso/<room>.pickle (seed 42), <room>_seed43.pickle, ...
cd "$(dirname "$0")" || exit 1
for room in "$@"; do
    [ -f "pso_$room.sh" ] || { echo "unknown room: $room"; exit 1; }
    for seed in 42 43 44 45 46 47 48 49 50 51; do
        job=pso_${room:0:1}_seed$seed
        if [ -n "$(squeue -h -u "$USER" -n "$job")" ]; then
            echo "$job is still queued or running, skipped"
        else
            sbatch --job-name="$job" "pso_$room.sh" --seed "$seed"
        fi
    done
done
