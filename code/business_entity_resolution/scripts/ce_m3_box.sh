#!/usr/bin/env bash
# Box: exp26/ce_m3 = bge-reranker-v2-m3 cross-encoder (trained on exactly the CE v1 pairs) as LightGBM features.
#   A    : fine-tuned e5 cands + m3 as sim_ce/sim_ce_rank/sim_ce_gap (v1 columns absent)      -> CV vs dg_ft_ce 0.98859
#   B    : fine-tuned e5 cands + v1 sim_ce* + m3 as sim_ce2/sim_ce2_rank/sim_ce2_gap         -> CV vs dg_ft_ce 0.98859
# Same flags as models/dg_ft_ce (scripts/dg_runs.sh) except --workers 6; each run starts only while the 1-min load < 10
# and MemAvailable is high enough. Test: merged cands are left ready (no predict). All outputs under $E.
set -uo pipefail
R=/data/amlc; E=$R/exp26/ce_m3; PY=/data/venv/bin/python; cd $R/code; S=$E/hub/exp26/ce_m3/scores
mkdir -p $E/logs $E/models
log(){ echo "[$(date -u +%H:%M:%S) UTC / $(TZ=Asia/Kolkata date +%H:%M) IST] $*"; }
hubwait(){ for i in $(seq 1 360); do $PY -c "
from huggingface_hub import HfApi; import sys
fs=set(HfApi().list_repo_files('Arushhh/amlc-work', repo_type='dataset')); sys.exit(0 if all(f in fs for f in sys.argv[1:]) else 1)" "$@" && return 0; sleep 30; done; return 1; }
get(){ $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Arushhh/amlc-work', repo_type='dataset', local_dir='$E/hub', allow_patterns=['exp26/ce_m3/scores/$1'])" > /dev/null; }
waitload(){ local need=$1; while :; do l=$(cut -d' ' -f1 /proc/loadavg); m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if awk "BEGIN{exit !($l < 10)}" && [ "$m" -ge "$need" ]; then log "go: load $l, MemAvailable ${m}G"; return; fi
  log "waiting: load $l, MemAvailable ${m}G (need < 10 and >= ${need}G)"; sleep 120; done; }
COMMON="--norm-dir $R/norm_v2 --pairs $R/parquet/pairs.parquet --gt $R/parquet/gt.parquet --folds-file $R/models/lgb_dense_spot/folds.parquet --folds 5 --max-s1 300000 --eval-universe cands --exclude-s1 $R/ft/out/train_s1_ids.parquet --workers 6"

log "waiting for held-out m3 scores"; hubwait exp26/ce_m3/scores/heldout.parquet || { log TIMEOUT; exit 1; }; get heldout.parquet
log "CE alone on the held-out pairs (labels from lgb_dense_ft OOF; same 1.88M pairs for v1 and m3)"
$PY - <<PY
import polars as pl, numpy as np
from sklearn.metrics import roc_auc_score, log_loss
oof = pl.read_parquet('$R/models/lgb_dense_ft/oof.parquet', columns=['s1_id', 'cand_id', 'label'])
c = pl.read_parquet('$R/norm/s1.parquet', columns=['entity_id', 'country']).rename({'entity_id': 's1_id'})
v1 = pl.read_parquet('$R/ce/hub/ce/scores/heldout.parquet').rename({'ce_logit': 'v1'})
m3 = pl.read_parquet('$S/heldout.parquet').rename({'ce_logit': 'm3'})
d = m3.join(v1, on=['s1_id', 'cand_id']).join(oof, on=['s1_id', 'cand_id']).join(c, on='s1_id', how='left')
print(f'pairs {d.height:,} (m3 {m3.height:,}, v1 {v1.height:,}), positives {int(d["label"].sum()):,}', flush=True)
for name, g in [('all', d)] + [(k[0], x) for k, x in d.group_by('country')]:
    y = g['label'].to_numpy(); out = []
    for col in ('v1', 'm3'):
        s = g[col].to_numpy(); p = np.clip(1 / (1 + np.exp(-s)), 1e-7, 1 - 1e-7); pr = s > 0
        tp = int((pr & (y == 1)).sum()); P = tp / max(pr.sum(), 1); Rc = tp / max((y == 1).sum(), 1)
        out.append(f'{col}: AUC {roc_auc_score(y, s):.5f} logloss {log_loss(y, p):.5f} P@0 {P:.4f} R@0 {Rc:.4f}')
    print(f'  {name:7s} n={g.height:>9,}  ' + ' | '.join(out), flush=True)
PY
log "merge train cands"
$PY $E/scripts/ce_merge_named.py sim_ce $R/dense_ft/train_cands_scored.parquet $E/train_cands_m3.parquet $S/heldout.parquet
$PY $E/scripts/ce_merge_named.py sim_ce2 $R/dense_ft_ce/train_cands_scored.parquet $E/train_cands_v1m3.parquet $S/heldout.parquet

waitload 26; log "TRAIN A (m3 as sim_ce)"
( AMLC_FREQ_RATE=1 nice -n 10 $PY -m src.train_matcher --cands $E/train_cands_m3.parquet $COMMON --out-dir $E/models/m3 > $E/logs/train_m3.log 2>&1
  log "A done rc=$? $(grep -h HEADLINE $E/logs/train_m3.log | tail -1)" ) &
sleep 600; waitload 30; log "TRAIN B (v1 sim_ce + m3 sim_ce2)"
( AMLC_FREQ_RATE=1 AMLC_EXTRA_SIMS=sim_ce2,sim_ce2_rank,sim_ce2_gap nice -n 10 $PY $E/scripts/with_extra_sims.py src.train_matcher --cands $E/train_cands_v1m3.parquet $COMMON --out-dir $E/models/v1m3 > $E/logs/train_v1m3.log 2>&1
  log "B done rc=$? $(grep -h HEADLINE $E/logs/train_v1m3.log | tail -1)" ) &

log "waiting for test m3 scores"
T="exp26/ce_m3/scores/score_test_part0.parquet exp26/ce_m3/scores/score_test_part1.parquet exp26/ce_m3/scores/score_test_part2.parquet exp26/ce_m3/scores/score_test_part3.parquet"
if hubwait $T exp26/ce_m3/scores/score_test_fr_w50.parquet exp26/ce_m3/scores/score_test_fr_stock.parquet; then
  get 'score_test_*'
  nice -n 10 $PY $E/scripts/ce_merge_named.py sim_ce $R/dense_ft/test_cands_scored.parquet $E/test_cands_m3.parquet $S/score_test_part{0,1,2,3}.parquet
  nice -n 10 $PY $E/scripts/ce_merge_named.py sim_ce2 $R/dense_ft_ce/test_cands_scored.parquet $E/test_cands_v1m3.parquet $S/score_test_part{0,1,2,3}.parquet
  ls -la $S
else log "TIMEOUT waiting for test scores"; fi
wait
echo "=== CV on identical 300k S1: dg_ft_ce (v1) / A m3 / B v1+m3 ==="; grep -h HEADLINE $R/train_dg_ft_ce.log $E/logs/train_m3.log $E/logs/train_v1m3.log
log CE_M3_BOX_DONE
