#!/bin/bash
# Heat guard: pauses the training of this queue while the computer is too hot and lets it go on when it has cooled down.
# It only ever touches the process group in queue/pid. A pause loses nothing: the processes are stopped, not ended.
# Start: setsid nohup queue/heat_guard.sh >> queue/heat.txt 2>&1 &      Stop: kill "$(cat queue/guard_pid)"   (lets a paused training go on)
cd "$(dirname "$0")/.." || exit 1
[ -f queue/guard_pid ] && kill -0 "$(cat queue/guard_pid)" 2>/dev/null && { echo "guard is already running"; exit 1; }
echo $$ > queue/guard_pid
HOT_CARD=90 HOT_DISK=82 COOL_CARD=80 COOL_DISK=77 COOL_CPU=92 CALM=6   # degrees; CALM: this many cool readings in a row, 10 s apart
paused= calm=0
group() { local p; p=$(cat queue/pid 2>/dev/null) && [ -n "$p" ] && kill -0 -- "-$p" 2>/dev/null && echo "$p"; }
say() { echo "== $(date '+%F %T') $*" | tee -a queue/log.txt; }
go_on() { local p; p=$(group) && kill -CONT -- "-$p"; paused=; calm=0; }
trap 'go_on; rm -f queue/guard_pid; exit 0' TERM INT
[ "$1" = paused ] && paused=1
while :; do
  sleep 10 & wait $!
  p=$(group) || { paused=; calm=0; continue; }
  card=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null); [[ $card =~ ^[0-9]+$ ]] || card=999
  cpu=$(sensors 2>/dev/null | awk '/Package id 0/{print int(substr($4,2)); exit}'); : "${cpu:=999}"
  disk=$(sensors 2>/dev/null | awk '/^Composite/{print int(substr($2,2)); exit}'); : "${disk:=999}"
  if [ -z "$paused" ]; then
    if (( card >= HOT_CARD || disk >= HOT_DISK )); then kill -STOP -- "-$p"; paused=1 calm=0; say "PAUSED by the heat guard: card $card, processor $cpu, disk $disk degrees. Goes on by itself; do not restart it."; fi
  else
    if (( card <= COOL_CARD && disk <= COOL_DISK && cpu <= COOL_CPU )); then calm=$((calm + 1)); else calm=0; fi
    if (( calm >= CALM )); then say "goes on: card $card, processor $cpu, disk $disk degrees"; go_on; fi
  fi
done
