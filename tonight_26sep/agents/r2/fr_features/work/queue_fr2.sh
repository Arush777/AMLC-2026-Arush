#!/usr/bin/env bash
# second local queue: waits for queue 1 (fr_freq, fr_side) then runs the listed France-route variants alone (>60 GB free)
H=$HOME/amlc_ws/agents/r2/fr_features
until grep -q "QUEUE_DONE" $H/logs/queue1.log 2>/dev/null; do sleep 20; done
for spec in "$@"; do
  IFS=: read NAME FR SIDE XD <<< "$spec"
  until [ "$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)" -gt 60 ]; do sleep 30; done
  bash $H/work/run_fr.sh $NAME $FR $SIDE $XD > $H/logs/$NAME.log 2>&1
done
echo QUEUE2_DONE
