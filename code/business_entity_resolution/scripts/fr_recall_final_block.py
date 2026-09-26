"""fr_recall: write the chosen block variant (default B = exact + typo twins pre/suf, cap 10) from the uncapped
key pairs as block_train.parquet (all train S1) and block_test.parquet (France test S1)."""
import os
import sys

import polars as pl

sys.path.insert(0, "/data/amlc/code")
from src.addr_block import rank_cap  # noqa: E402

OUT = "/data/amlc/exp26/fr_recall"
KEYS = os.environ.get("KEYS", "exact,pre,suf").split(","); CAP = int(os.environ.get("CAP", "10"))
for src, dst in (("keypairs_train", "block_train"), ("keypairs_testFR", "block_test")):
    b = rank_cap(pl.read_parquet(f"{OUT}/{src}.parquet"), KEYS, CAP)
    b.write_parquet(f"{OUT}/{dst}.parquet")
    print(f"{dst}: keys {KEYS} cap {CAP}: {b.height:,} pairs, {b['s1_id'].n_unique():,} S1, by country "
          f"{dict(b.group_by('country').len().iter_rows())}", flush=True)
