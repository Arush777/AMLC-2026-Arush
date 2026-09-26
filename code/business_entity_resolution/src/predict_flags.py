"""src.predict with extra boolean candidate columns used as model features (pair of src.train_matcher_flags).

    AMLC_EXTRA_FLAGS=f_addr_key python -m src.predict_flags --cands ... (same arguments as src.predict)

Appends the columns named in AMLC_EXTRA_FLAGS to src.features.BLOCK_FLAGS before src.predict (and through it
src.train_matcher, whose CAND_COLUMNS are built at import time) is imported, so a model trained with
src.train_matcher_flags finds its flag features in the test candidates. Nothing else changes.
"""
from __future__ import annotations

import os
import sys

from src import features as _F

for _c in [c.strip() for c in os.environ.get("AMLC_EXTRA_FLAGS", "").split(",") if c.strip()]:
    if _c not in _F.BLOCK_FLAGS:
        _F.BLOCK_FLAGS.append(_c)

from src import predict as _P  # noqa: E402  (must follow the BLOCK_FLAGS extension)

if __name__ == "__main__":
    sys.exit(_P.main())
