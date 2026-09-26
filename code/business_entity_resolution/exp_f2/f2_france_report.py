"""exp26/f2: France diagnostics with the unchanged exp26/mech/mech_france.py `report` (empty rate, pairs/S1, accepted
mx_cat_swap pairs, address x name cells), outputs redirected to /data/amlc/exp26/f2/report (inputs stay in exp26/mech).
Usage: f2_france_report.py PAIR_PROBS RUN_DIR TAG"""
import os, sys
sys.path.insert(0, '/data/amlc/exp26/mech')
import mech_france as mf
mf.M = '/data/amlc/exp26/f2/report'; os.makedirs(mf.M, exist_ok=True)
probs, run_dir, tag = sys.argv[1:4]
sys.argv = ['mech_france.py', 'report', '--probs', probs, '--run-dir', run_dir, '--tag', tag,
            '--mx-cands', '/data/amlc/exp26/mech/cands_fr_test_mx.parquet', '--mx-filepairs', '/data/amlc/exp26/mech/filepairs_mx.parquet']
raise SystemExit(mf.main())
