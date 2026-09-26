"""Run a src module (src.train_matcher / src.predict) with extra candidate-score columns used as features, without
editing src/: AMLC_EXTRA_SIMS=sim_ce2,sim_ce2_rank,sim_ce2_gap appends them to features.BLOCK_SIMS (in place, before
the module is executed, so CAND_COLUMNS and build_features see them; missing columns become -1 like any BLOCK_SIMS).
Usage (cwd = code root): AMLC_EXTRA_SIMS=... python scripts/with_extra_sims.py src.train_matcher --cands ... [args]
The same AMLC_EXTRA_SIMS must be set when predicting with a model trained this way."""
import os, sys, runpy
sys.path.insert(0, os.getcwd())
import src.features as F  # noqa: E402
extra = [x for x in os.environ.get('AMLC_EXTRA_SIMS', '').split(',') if x and x not in F.BLOCK_SIMS]
F.BLOCK_SIMS.extend(extra)
print(f'with_extra_sims: BLOCK_SIMS += {extra}', flush=True)
mod = sys.argv[1]; sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name='__main__', alter_sys=True)
