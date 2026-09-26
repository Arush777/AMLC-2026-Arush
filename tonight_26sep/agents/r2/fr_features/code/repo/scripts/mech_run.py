"""Run src.train_matcher / src.predict with the candidate table's mx_* columns carried as features.

    python scripts/mech_run.py train   <src.train_matcher args>
    python scripts/mech_run.py predict <src.predict args>

src.features.build_features carries every numeric ``mx_*`` column of the candidate table as a feature,
but src.train_matcher.read_cands (also used by src.predict) whitelists the known candidate columns
(CAND_COLUMNS). This launcher widens that whitelist at runtime to CAND_COLUMNS + the table's mx_*
columns and otherwise runs the unchanged entry points. Without mx_* columns it behaves exactly like
``python -m src.train_matcher`` / ``python -m src.predict``.

fr_features (round 2) additions, all optional and off by default:
  FRF_SIDE=a.parquet[,b.parquet]  side tables (s1_id, cand_id, mx_* ...) aligned to the candidate rows BY KEY; rows
                                  absent from a side table get null (-> NaN feature). Only the listed mx_ columns are added.
  FRF_KEEP_MX=col1,col2|all       which of the TABLE's own mx_ columns to carry (default all).
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import src.train_matcher as tm  # noqa: E402
from src.features import MX_PREFIX  # noqa: E402


def _add_side(df: pl.DataFrame, side_paths: list) -> pl.DataFrame:
    n = df.height
    keys = None
    for sp in side_paths:
        names = pq.ParquetFile(sp).schema_arrow.names
        feats = [c for c in names if c.startswith(MX_PREFIX)]
        side = pl.read_parquet(sp, columns=["_r", "s1_id", "cand_id"] + feats) if "_r" in names else None
        j = None
        if side is not None and os.environ.get("FRF_SIDE_BY_ROW", "0") == "1" and int(side["_r"].max()) < n:
            # side table built from this very candidate file: align by row index, verify every key (cheap gather)
            r = side["_r"].to_numpy()
            ok = (df["s1_id"].cast(pl.Utf8).gather(r) == side["s1_id"]).all() and \
                 (df["cand_id"].cast(pl.Utf8).gather(r) == side["cand_id"]).all()
            if ok:
                j = side
                print(f"[mech_run] side {sp}: aligned by row index (all keys verified)", flush=True)
        if j is None:
            if keys is None:
                keys = df.select(pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8)).with_row_index("_r")
            side = pl.read_parquet(sp, columns=["s1_id", "cand_id"] + feats).with_columns(
                pl.col("s1_id").cast(pl.Utf8), pl.col("cand_id").cast(pl.Utf8))
            j = keys.join(side, on=["s1_id", "cand_id"], how="inner")
        r = j["_r"].to_numpy()
        cols = []
        for c in feats:
            buf = np.full(n, np.nan, dtype=np.float32)
            buf[r] = j[c].cast(pl.Float32).fill_null(np.nan).to_numpy()
            cols.append(pl.Series(c, buf).fill_nan(None))
        df = df.hstack(cols)
        print(f"[mech_run] side {sp}: {side.height:,} rows, matched {j.height:,} candidate rows, added {feats}", flush=True)
        del side, j
    return df


def read_cands_mx(path: str) -> pl.DataFrame:
    names = pq.ParquetFile(path).schema_arrow.names
    missing = {"s1_id", "cand_id"} - set(names)
    if missing:
        raise ValueError(f"{path}: candidate parquet lacks {sorted(missing)}")
    keep = os.environ.get("FRF_KEEP_MX", "all")
    mxs = [c for c in names if c.startswith(MX_PREFIX)]
    if keep != "all":
        allow = set(filter(None, keep.split(",")))
        mxs = [c for c in mxs if c in allow]
    cols = [c for c in tm.CAND_COLUMNS if c in names] + mxs
    df = pl.read_parquet(path, columns=cols)
    mx = [c for c in cols if c.startswith(MX_PREFIX)]
    print(f"[mech_run] {path}: {df.height:,} rows, {len(mx)} mx_ columns carried: {mx}", flush=True)
    side = [p for p in os.environ.get("FRF_SIDE", "").split(",") if p.strip()]
    if side:
        df = _add_side(df, side)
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
