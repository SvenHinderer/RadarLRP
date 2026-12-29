#!/bin/bash
# Runs a list of run scripts, one after the other.
#
# Every script gets a fresh MATLAB process, which gives back all memory after
# each script. If MATLAB crashes or is killed, the same script is started
# again; it skips the trajectories that are already written (is_simulated.m).
#
# Usage, in this folder, with a text file that has one script name per line
# (empty lines and everything after a # are ignored):
#     bash run_list.sh my_list.txt
# or with the script names directly:
#     bash run_list.sh main_small_f1_opt main_small_f2_opt
#
# all_scripts.txt lists all run scripts; copy lines from it into your own
# lists, one list per terminal. A script must only be in one running list.
#
# Options, set in front of the command:
#     TRAJ_PER_MATLAB=3 bash run_list.sh my_list.txt    restart MATLAB after every
#                                                       3 trajectories (default 10:
#                                                       one whole script)
#     MATLAB=/path/to/matlab bash run_list.sh ...       another MATLAB than "matlab"
#
# The output of every MATLAB start is also written to logs/.
# To stop: press Ctrl-C; if MATLAB then shows its prompt, type "exit".

USAGE="usage: bash run_list.sh LIST.txt   or   bash run_list.sh SCRIPT [SCRIPT ...]"
if [ $# -lt 1 ]; then
    echo "$USAGE"; exit 2
fi

# the list: a text file, or the script names themselves
SCRIPTS=()
if [ $# -eq 1 ] && [ -f "$1" ] && [ "${1%.m}" = "$1" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%%#*}
        line=$(printf '%s' "$line" | tr -d '[:space:]')
        if [ -n "$line" ]; then
            SCRIPTS+=("$line")
        fi
    done < "$1"
else
    SCRIPTS=("$@")
fi
if [ ${#SCRIPTS[@]} -eq 0 ]; then
    echo "the list is empty"; exit 2
fi

MATLAB=${MATLAB:-matlab}
TRAJ_PER_MATLAB=${TRAJ_PER_MATLAB:-10}
MAX_ATTEMPTS=5      # failed starts of one script before the next one is taken
case "$TRAJ_PER_MATLAB" in
    ''|*[!0-9]*|0) echo "TRAJ_PER_MATLAB must be a whole number from 1"; exit 2 ;;
esac

cd "$(dirname "$0")" || exit 1
mkdir -p logs
export RT_TRAJ_PER_SESSION=$TRAJ_PER_MATLAB
trap 'echo; echo "stopped by the user"; exit 130' INT

echo "=== $(date '+%F %T')  ${#SCRIPTS[@]} scripts: ${SCRIPTS[*]} ==="
NOT_FINISHED=()
for name in "${SCRIPTS[@]}"; do
    script=${name%.m}
    if [ ! -f "$script.m" ]; then
        echo "=== no run script $script.m in this folder, skipped ==="
        NOT_FINISHED+=("$script")
        continue
    fi
    attempt=1
    while true; do
        log="logs/${script}_$(date '+%Y%m%d_%H%M%S').log"
        echo "=== $(date '+%F %T')  $script, start $attempt, log: $log ==="
        "$MATLAB" -nodesktop -nosplash -logfile "$log" -r "try, $script; catch err, disp(getReport(err)); exit(1); end, exit(4*double(stopped_early))"
        code=$?
        if [ "$code" -eq 0 ]; then              # the script is finished
            break
        elif [ "$code" -eq 4 ]; then            # trajectories left: again, in a fresh MATLAB
            attempt=1
        elif [ "$attempt" -lt "$MAX_ATTEMPTS" ]; then
            attempt=$((attempt + 1))
            echo "MATLAB stopped with exit code $code; starting $script again in 30 s"
            sleep 30
        else
            echo "$script stopped $MAX_ATTEMPTS times in a row; going on with the next script"
            NOT_FINISHED+=("$script")
            break
        fi
    done
done

if [ ${#NOT_FINISHED[@]} -eq 0 ]; then
    echo "=== $(date '+%F %T')  list finished ==="
else
    echo "=== $(date '+%F %T')  list done, NOT finished: ${NOT_FINISHED[*]} ==="
fi
