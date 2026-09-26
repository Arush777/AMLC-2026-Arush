#!/bin/bash
# waits for the first fr_recall chain (analysis + w50 unions), then builds the STOCK union (no e5) and runs the
# two encoder-free LOCO directions sequentially (workers 6 when the 1-min load < 10, else 3).
OUT=/data/amlc/exp26/fr_recall; cd $OUT
while kill -0 $1 2>/dev/null; do sleep 30; done
echo "$(date -u +%FT%TZ) chain1 finished"
POLARS_MAX_THREADS=3 OMP_NUM_THREADS=3 nice -n 10 /data/venv/bin/python code/fr_recall_union.py stock_train > union_stock.log 2>&1 || { echo "union failed"; exit 1; }
echo "$(date -u +%FT%TZ) stock union done: $(tail -1 union_stock.log)"
for C in India US; do
  L=$(awk '{print int($1)}' /proc/loadavg); W=3; [ $L -lt 10 ] && W=6
  bash code/fr_recall_loco.sh $W $C
done
echo "$(date -u +%FT%TZ) chain2 done"
