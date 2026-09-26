"""src.train_matcher with extra boolean candidate columns used as model features.

    AMLC_EXTRA_FLAGS=f_addr_key python -m src.train_matcher_flags --cands ... (same arguments as src.train_matcher)

src.features only turns the candidate columns listed in BLOCK_FLAGS (f_name, f_nameaddr, f_addr, f_word)
into features. This wrapper appends the columns named in AMLC_EXTRA_FLAGS (comma-separated, e.g. the
address-key block flag f_addr_key written by scripts/fr_recall_union.py) to that list BEFORE
src.train_matcher is imported (its CAND_COLUMNS are built at import time), then runs its main().
Rows without the column value get 0 (features.py fills null flags with 0). Nothing else changes.
"""
from __future__ import annotations

import os
import sys

from src import features as _F

for _c in [c.strip() for c in os.environ.get("AMLC_EXTRA_FLAGS", "").split(",") if c.strip()]:
    if _c not in _F.BLOCK_FLAGS:
        _F.BLOCK_FLAGS.append(_c)

from src import train_matcher as _TM  # noqa: E402  (must follow the BLOCK_FLAGS extension)

if __name__ == "__main__":
    sys.exit(_TM.main())
