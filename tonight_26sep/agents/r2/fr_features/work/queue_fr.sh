#!/usr/bin/env bash
# run France-route variants one after another (each alone), waiting for >60 GB available before each start
H=$HOME/amlc_ws/agents/r2/fr_features
until grep -q "FR_DONE" $H/logs/fr_all.log 2>/dev/null; do sleep 20; done
for spec in "$@"; do
  IFS=: read NAME FR SIDE XD <<< "$spec"
  until [ "$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)" -gt 60 ]; do sleep 30; done
  bash $H/work/run_fr.sh $NAME $FR $SIDE $XD > $H/logs/$NAME.log 2>&1
done
echo QUEUE_DONE
