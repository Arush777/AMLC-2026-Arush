#!/bin/bash
# sequential fr_recall pipeline (3 threads): STOCK union (no e5) -> recall analysis (B10) -> LOCO India ->
# w50 train / France test unions -> LOCO US. LOCO workers 6 when the 1-min load < 10, else 3.
OUT=/data/amlc/exp26/fr_recall; cd $OUT
export POLARS_MAX_THREADS=3 OMP_NUM_THREADS=3
say() { echo "$(date -u +%FT%TZ) $*"; }
freegb() { df -BG --output=avail /data | tail -1 | tr -dc 0-9; }
waitdisk() { until [ $(freegb) -ge $1 ]; do say "waiting for disk: $(freegb)G free"; sleep 60; done; }
loco() { L=$(awk '{print int($1)}' /proc/loadavg); W=3; [ $L -lt 10 ] && W=6; bash code/fr_recall_loco.sh $W $1; }
waitdisk 4
nice -n 10 /data/venv/bin/python code/fr_recall_union.py stock_train > union_stock.log 2>&1 || { say "stock union failed"; exit 1; }
say "stock union: $(tail -1 union_stock.log)"
nice -n 10 /data/venv/bin/python code/fr_recall_block.py > block.log 2>&1; say "analysis rc=$?"
loco India
waitdisk 6
nice -n 10 /data/venv/bin/python code/fr_recall_union.py w50_train > union_w50.log 2>&1; say "w50 union rc=$? $(tail -1 union_w50.log)"
nice -n 10 /data/venv/bin/python code/fr_recall_union.py w50_testFR > union_testFR.log 2>&1; say "testFR union rc=$? $(tail -1 union_testFR.log)"
loco US
say "chain3 done"
