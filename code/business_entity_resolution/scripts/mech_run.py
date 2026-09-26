"""Run src.train_matcher / src.predict with the candidate table's mx_* columns carried as features.

    python scripts/mech_run.py train   <src.train_matcher args>
    python scripts/mech_run.py predict <src.predict args>

src.features.build_features carries every numeric ``mx_*`` column of the candidate table as a feature,
but src.train_matcher.read_cands (also used by src.predict) whitelists the known candidate columns
(CAND_COLUMNS). This launcher widens that whitelist at runtime to CAND_COLUMNS + the table's mx_*
columns and otherwise runs the unchanged entry points. Without mx_* columns it behaves exactly like
``python -m src.train_matcher`` / ``python -m src.predict``.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import polars as pl  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import src.train_matcher as tm  # noqa: E402
from src.features import MX_PREFIX  # noqa: E402


def read_cands_mx(path: str) -> pl.DataFrame:
    names = pq.ParquetFile(path).schema_arrow.names
    missing = {"s1_id", "cand_id"} - set(names)
    if missing:
        raise ValueError(f"{path}: candidate parquet lacks {sorted(missing)}")
    cols = [c for c in tm.CAND_COLUMNS if c in names] + [c for c in names if c.startswith(MX_PREFIX)]
    df = pl.read_parquet(path, columns=cols)
    mx = [c for c in cols if c.startswith(MX_PREFIX)]
    print(f"[mech_run] {path}: {df.height:,} rows, {len(mx)} mx_ columns carried: {mx}", flush=True)
    return df


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "predict"):
        raise SystemExit(__doc__)
    cmd, argv = sys.argv[1], sys.argv[2:]
    tm.read_cands = read_cands_mx
    if cmd == "train":
        return tm.main(argv)
    import src.predict as pr
    pr.read_cands = read_cands_mx
    return pr.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
