#!/bin/bash
# Training queue: one job after the other on the graphics card. A job is a line "config fold" in queue/jobs.txt.
# Stop:      kill -TERM -- -$(cat queue/pid)        (the whole group, helpers included)
# Go on:     setsid nohup queue/run.sh >> queue/log.txt 2>&1 &     finished jobs are skipped, train.py goes on after the last saved epoch
cd "$(dirname "$0")/.." || exit 1
[ -f queue/pid ] && kill -0 -- "-$(cat queue/pid)" 2>/dev/null && { echo "queue is already running"; exit 1; }
echo $$ > queue/pid; touch queue/done.txt queue/failed.txt
python=${PYTHON:-python}   # another one: PYTHON=/path/to/python queue/run.sh
pin=; [ -z "$CORES" ] || pin="taskset -c $CORES"   # all processor cores; only some: CORES=8-23 queue/run.sh (the slower ones of the computer used here)
while :; do
  job=$(grep -vxFf <(cat queue/done.txt queue/failed.txt; echo '#none#') queue/jobs.txt | grep -v '^#' | grep -m1 .) || break
  set -- $job; echo "== $(date '+%F %T') start $job"
  if $pin "$python" -W ignore train.py --config "configs/$1.json" --fold "$2"; then echo "$job" >> queue/done.txt; echo "== $(date '+%F %T') done $job"
  else echo "$job" >> queue/failed.txt; echo "== $(date '+%F %T') FAILED $job"; fi
done
echo "== $(date '+%F %T') queue empty"; rm -f queue/pid
