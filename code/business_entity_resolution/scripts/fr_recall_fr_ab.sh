#!/bin/bash
# fr_recall: France A/B with the EXISTING w50 France scorer (models/lgb_dense_w50, not retrained, f_addr_key unused):
# A = France w50 candidates, B = France w50 candidates U address block (w50 e5 sims filled). Same model, code, decode.
OUT=/data/amlc/exp26/fr_recall; R=/data/amlc; cd $R/code
export POLARS_MAX_THREADS=3 OMP_NUM_THREADS=3
[ -s $OUT/fr_ab/A_cands.parquet ] || { mkdir -p $OUT/fr_ab; /data/venv/bin/python -c "
import polars as pl
fr = pl.read_parquet('$R/frsyn/fr_t1.parquet', columns=['entity_id']).rename({'entity_id': 's1_id'})
pl.scan_parquet('$R/dense_w50/test_cands_scored.parquet').join(fr.lazy(), on='s1_id', how='semi').sink_parquet('$OUT/fr_ab/A_cands.parquet')
"; }
for V in A B; do
  C=$OUT/fr_ab/A_cands.parquet; [ $V = B ] && C=$OUT/test_cands_w50_addr_FR_e5.parquet
  [ -s $OUT/fr_ab/$V/pair_probs.parquet ] && continue
  nice -n 10 /data/venv/bin/python -m src.predict --cands $C --norm-dir $R/norm --model-dir $R/models/lgb_dense_w50 \
    --s1 $R/frsyn/fr_t1.parquet --out-dir $OUT/fr_ab/$V --workers 3 --save-probs > $OUT/fr_ab/predict_$V.log 2>&1
  echo "$(date -u +%FT%TZ) predict $V rc=$?"
done
