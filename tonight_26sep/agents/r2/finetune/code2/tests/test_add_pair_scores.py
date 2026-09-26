"""Test for src.add_pair_scores on a tiny synthetic dataset.

Run with `python tests/test_add_pair_scores.py` (or pytest). Needs numpy, pyarrow, scipy and
scikit-learn only. The normalised tables are produced by scripts/preprocess_normalize.py's own
record code (with a small inline transliteration lexicon), so they have the exact on-box schema.
Three countries; one Devanagari vendor name that transliterates to its S1 counterpart; fake e5
embeddings (random unit vectors, float16) with one S3 id missing from both variants, one S1 id
missing from e5_full, and the e5_full S3 rows stored in a shuffled order (ids parquet differs
from the norm order). The CLI runs twice (threads + forked tokeniser + tiny chunks, then
single-worker + mmap + default chunks) and must give the same numbers.
"""
import importlib.util
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
K1, B = 1.5, 0.75

US_A = ["Holloway", "Prime", "Westbrook", "Summit", "Riverside", "Oakridge", "Maple", "Cedar", "Liberty", "Pioneer"]
US_B = ["Dental", "Pediatric", "Seafood", "Consulting", "Logistics", "Realty", "Bakery", "Auto", "Fitness"]
US_C = ["Group", "LLC", "Inc", "Services", "Center"]
US_ST = ["Elm Street", "Oak Road", "Lake Drive", "Hill Avenue", "Pine Court", "Sunset Boulevard"]
US_CITY = ["High Point, NC", "Phoenix, AZ", "Tahlequah, OK", "Fort Worth, TX", "Morganton, NC"]
IN_A = ["Aditya", "Krishna", "Ganesh", "Lakshmi", "Durga", "Om", "Vishnu", "Maruti", "Surya"]
IN_B = ["Marketing", "Properties", "Traders", "Textiles", "Pharma", "Constructions", "Motors", "Foods"]
IN_C = ["Private Limited", "LLP", "Pvt Ltd"]
IN_LOC = ["Gulmohar Colony", "Subhash Nagar", "Civil Lines", "Banjara Hills", "Salt Lake"]
IN_CITY = ["Bhopal, Madhya Pradesh", "New Delhi, Delhi", "Bengaluru, Karnataka", "Kolkata, West Bengal"]
FR_A = ["Boulangerie", "Atelier", "Maison", "Cabinet", "Garage", "Pharmacie", "Librairie"]
FR_B = ["Dupont", "Martin", "Lefèvre", "Moreau", "Bernard", "Petit", "Rousseau"]
FR_C = ["SARL", "SAS", "EURL"]
FR_ST = ["de la Paix", "Victor Hugo", "des Lilas", "Pasteur", "du Moulin"]
FR_CITY = ["Lille, Hauts-de-France", "Bordeaux, Nouvelle-Aquitaine", "Nantes, Pays de la Loire"]

# special records
SAME_S1, SAME_S2 = "S1-US-SAME", "S2-US-SAME"            # identical S1 / S2 records and vectors
DISJ_S1, DISJ_S2 = "S1-US-DISJ", "S2-US-DISJ"            # no shared word
INDIC_S1, INDIC_S2 = "S1-IN-SHREE", "S2-IN-SHREE"        # Latin S1, Devanagari vendor name
MISS_S3 = "S3-US-NOEMB"                                  # missing from both embedding variants
MISS_S1_FULL = "S1-FR-NOFULL"                            # missing from e5_full only
LEXICON = {"श्री": "shree", "बालाजी": "balaji", "एंटरप्राइजेज": "enterprises", "प्राइवेट": "private",
           "लिमिटेड": "limited"}


def _ppn():
    spec = importlib.util.spec_from_file_location("preprocess_normalize_t", ROOT / "scripts" / "preprocess_normalize.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.NAME_LEX = dict(LEXICON)  # non-empty -> work() does not read the on-disk lexicons
    m.ADDR_LEX = {}
    return m


def _rand_record(country, rng):
    if country == "US":
        return (f"{rng.choice(US_A)} {rng.choice(US_B)} {rng.choice(US_C)}",
                f"{rng.randint(10, 9999)} {rng.choice(US_ST)}, {rng.choice(US_CITY)}")
    if country == "India":
        return (f"{rng.choice(IN_A)} {rng.choice(IN_B)} {rng.choice(IN_C)}",
                f"{rng.randint(1, 999)}/{rng.randint(1, 99)}, {rng.choice(IN_LOC)}, {rng.choice(IN_CITY)}")
    return (f"{rng.choice(FR_A)} {rng.choice(FR_B)} {rng.choice(FR_C)}",
            f"{rng.randint(1, 200)} rue {rng.choice(FR_ST)}, {rng.choice(FR_CITY)}")


def make_raw(rng):
    """{table: [(entity_id, name, address, country)]}"""
    code = {"US": "US", "India": "IN", "France": "FR"}
    n = {"US": (10, 9, 8), "India": (7, 6, 6), "France": (6, 5, 5)}
    raw = {"s1": [], "s2": [], "s3": []}
    for c, sizes in n.items():
        for tbl, k in zip(("s1", "s2", "s3"), sizes):
            for i in range(k):
                raw[tbl].append((f"{tbl.upper()}-{code[c]}-{i}", *_rand_record(c, rng), c))
    raw["s1"] += [(SAME_S1, "Summit Seafood Group", "4410 Lake Drive, Fort Worth, TX", "US"),
                  (DISJ_S1, "Holloway Dental LLC", "1200 Elm Street, Phoenix, AZ", "US"),
                  (INDIC_S1, "Shree Balaji Enterprises Private Limited", "12, MG Road, Pune, Maharashtra", "India"),
                  (MISS_S1_FULL, "Maison Martin SARL", "5 rue Pasteur, Nantes, Pays de la Loire", "France")]
    raw["s2"] += [(SAME_S2, "Summit Seafood Group", "4410 Lake Drive, Fort Worth, TX", "US"),
                  (DISJ_S2, "Keystone Bakery Inc", "77 Sunset Boulevard, Tahlequah, OK", "US"),
                  (INDIC_S2, "श्री बालाजी एंटरप्राइजेज प्राइवेट लिमिटेड", "12, MG Road, Pune, Maharashtra", "India")]
    raw["s3"] += [(MISS_S3, "Prime Realty Center", "4410 Lake Drive, Fort Worth, TX", "US")]
    return raw


def write_norm(nd: Path, raw):
    m = _ppn()
    nd.mkdir(parents=True, exist_ok=True)
    tabs = {}
    for tbl, recs in raw.items():
        rows, errs = m.work(tuple(list(x) for x in zip(*recs)))
        assert errs == 0
        t = m._to_table(rows)
        pq.write_table(t, nd / f"{tbl}.parquet")
        tabs[tbl] = t.to_pylist()
    return tabs


def write_embeddings(ed: Path, tabs, rng_np, dim=16):
    """Random unit vectors (float16) per record and variant; returns {variant: {id: float32 vector}}."""
    vecs = {}
    for variant in ("full", "name"):
        d = ed / f"e5_{variant}"
        d.mkdir(parents=True, exist_ok=True)
        V = {}
        for tbl in ("s1", "s2", "s3"):
            ids = [r["entity_id"] for r in tabs[tbl]]
            X = rng_np.standard_normal((len(ids), dim)).astype(np.float32)
            X /= np.linalg.norm(X, axis=1, keepdims=True)
            X = X.astype(np.float16)
            for i, e in enumerate(ids):
                V[e] = X[i]
            keep = [i for i, e in enumerate(ids) if e != MISS_S3 and not (variant == "full" and e == MISS_S1_FULL)]
            if tbl == "s3" and variant == "full":
                keep = list(np.random.default_rng(5).permutation(keep))  # rows stored in a different order
            np.save(d / f"{tbl}.npy", X[keep])
            pq.write_table(pa.table({"entity_id": pa.array([ids[i] for i in keep], pa.string())}),
                           d / f"{tbl}_ids.parquet")
        vecs[variant] = V
    # the identical S1/S2 pair shares its vectors (a "self-pair")
    for variant in ("full", "name"):
        X2 = np.load(ed / f"e5_{variant}" / "s2.npy")
        ids2 = pq.read_table(ed / f"e5_{variant}" / "s2_ids.parquet").column("entity_id").to_pylist()
        X2[ids2.index(SAME_S2)] = vecs[variant][SAME_S1]
        np.save(ed / f"e5_{variant}" / "s2.npy", X2)
        vecs[variant][SAME_S2] = vecs[variant][SAME_S1]
    for variant in vecs:
        vecs[variant].pop(MISS_S3)
    vecs["full"].pop(MISS_S1_FULL)
    return vecs


def make_cands(path: Path, tabs, rng):
    s1 = tabs["s1"]
    pool = [(r, "S2") for r in tabs["s2"]] + [(r, "S3") for r in tabs["s3"]]
    rows = []
    for a in s1:
        same_c = [(p, s) for p, s in pool if p["country"] == a["country"]]
        chosen = rng.sample(same_c, min(9, len(same_c)))
        must = {SAME_S1: SAME_S2, DISJ_S1: DISJ_S2, INDIC_S1: INDIC_S2}.get(a["entity_id"])
        extra = [ps for ps in same_c if ps[0]["entity_id"] in (must, MISS_S3)]
        for p, s in {pp["entity_id"]: (pp, ss) for pp, ss in chosen + extra}.values():
            rows.append((a["entity_id"], p["entity_id"], a["country"], s))
    rng.shuffle(rows)  # countries interleaved: output order must follow the input, not the country loop
    n = len(rows)
    nr = np.random.default_rng(3)
    sim_name = nr.random(n).astype(np.float32)
    rank = nr.integers(0, 20, n).astype(np.int16)
    t = pa.table({
        "s1_id": pa.array([r[0] for r in rows], pa.large_string()),
        "cand_id": pa.array([r[1] for r in rows], pa.large_string()),
        "country": pa.array([r[2] for r in rows], pa.large_string()),
        "src": pa.array([r[3] for r in rows], pa.large_string()),
        "sim_name": pa.array(sim_name, mask=nr.random(n) < 0.1),
        "f_name": pa.array(nr.random(n) < 0.5),
        "from_reverse": pa.array(nr.random(n) < 0.2),
        "rank_name": pa.array(rank, mask=nr.random(n) < 0.3),
        "is_match": pa.array([r[0].split("-", 1)[1] == r[1].split("-", 1)[1] for r in rows]),
    })
    pq.write_table(t, path, row_group_size=40, compression="zstd")
    return t


# ------------------------------------------------------------------ independent BM25 reference
def _toks(s):
    return re.findall(r"(?u)\b\w+\b", s.lower())


def _text(r):
    name = r["name_translit"] if (r["name_translit"] or "").strip() else (r["name_core"] or "")
    return name + " " + " ".join(r["addr_tokens_translit"] or [])


def bm25_reference(tabs, cands):
    pool_by_c = {}
    for tbl in ("s2", "s3"):
        for r in tabs[tbl]:
            pool_by_c.setdefault(r["country"], []).append(r)
    stats = {}
    for c, recs in pool_by_c.items():
        docs = {r["entity_id"]: Counter(_toks(_text(r))) for r in recs}
        df = Counter(t for tf in docs.values() for t in tf)
        avgdl = sum(sum(tf.values()) for tf in docs.values()) / len(docs)
        stats[c] = (docs, df, len(docs), avgdl)
    s1 = {r["entity_id"]: r for r in tabs["s1"]}

    def w(tf, dl, dfv, N, avgdl):
        idf = math.log((N - dfv + 0.5) / (dfv + 0.5) + 1.0)
        return idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / avgdl))

    out, outn = [], []
    for a, b, c in zip(cands["s1_id"], cands["cand_id"], cands["country"]):
        docs, df, N, avgdl = stats[c]
        q = Counter(_toks(_text(s1[a])))
        d = docs[b]
        dl, dlq = sum(d.values()), sum(q.values())
        sc = sum(w(d[t], dl, df[t], N, avgdl) for t in q if t in d)
        self_sc = sum(w(q[t], dlq, df.get(t, 0), N, avgdl) for t in q)
        out.append(sc)
        outn.append(sc / self_sc if self_sc > 0 else float("nan"))
    return np.array(out), np.array(outn)


def _run(args):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    if sys.platform == "darwin":  # fork-based tokeniser workers on macOS
        env.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
    r = subprocess.run([sys.executable, "-m", "src.add_pair_scores", *args], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-5000:], r.stderr[-5000:])
        raise AssertionError(f"add_pair_scores failed: {args}")
    return r.stdout, r.stderr


def test_add_pair_scores():
    d = Path(tempfile.mkdtemp(prefix="pairscores_"))
    rng = random.Random(11)
    raw = make_raw(rng)
    tabs = write_norm(d / "norm", raw)
    vecs = write_embeddings(d / "emb", tabs, np.random.default_rng(7))
    cin = make_cands(d / "cands.parquet", tabs, rng)
    n = cin.num_rows
    assert pq.ParquetFile(d / "cands.parquet").metadata.num_row_groups > 3

    # sanity of the synthetic data itself
    by_id = {r["entity_id"]: r for t in tabs.values() for r in t}
    assert by_id[INDIC_S2]["name_has_indic_script"] and not re.search(r"[a-z]", by_id[INDIC_S2]["raw_name"])
    assert _text(by_id[INDIC_S2]) == _text(by_id[INDIC_S1]), (_text(by_id[INDIC_S2]), _text(by_id[INDIC_S1]))
    assert not set(_toks(_text(by_id[DISJ_S1]))) & set(_toks(_text(by_id[DISJ_S2])))

    common = ["--norm-dir", str(d / "norm"), "--split", "train", "--emb-dir", str(d / "emb"), "--bm25"]
    out1, err1 = _run(["--cands", str(d / "cands.parquet"), "--out", str(d / "out1.parquet"), *common,
                       "--workers", "2", "--chunk-pairs", "37", "--block-rows", "5", "--batch-rows", "64",
                       "--tok-part-rows", "5"])
    out2, _ = _run(["--cands", str(d / "cands.parquet"), "--out", str(d / "out2.parquet"), *common,
                    "--workers", "1", "--no-in-memory"])
    print(out1[-2500:])
    assert "does not match the norm parquet order" in err1 and "missing from the e5_full" in err1 and "missing from the e5_name" in err1

    r1 = pq.read_table(d / "out1.parquet")
    r2 = pq.read_table(d / "out2.parquet")
    new = ["sim_e5_full", "sim_e5_name", "sim_bm25_word", "sim_bm25_word_norm"]
    # all input columns preserved (values, types, order of rows and columns); new ones appended
    assert r1.column_names == cin.column_names + new, r1.column_names
    assert r1.select(cin.column_names).equals(cin)
    assert all(r1.schema.field(c).type == pa.float32() for c in new)
    assert r1.num_rows == n

    col = {c: r1.column(c).to_numpy(zero_copy_only=False).astype(np.float64) for c in new}
    for c in new:  # the two execution modes agree
        np.testing.assert_allclose(col[c], r2.column(c).to_numpy(zero_copy_only=False), rtol=1e-6, atol=1e-6,
                                   equal_nan=True)
    s1_ids = cin.column("s1_id").to_pylist()
    cand_ids = cin.column("cand_id").to_pylist()

    # ---- embeddings: manual dot products, NaN for missing ids, 1.0 for the self-pair
    for variant in ("full", "name"):
        V = vecs[variant]
        got = col[f"sim_e5_{variant}"]
        exp = np.array([float(V[a].astype(np.float32) @ V[b].astype(np.float32)) if (a in V and b in V) else np.nan
                        for a, b in zip(s1_ids, cand_ids)])
        assert np.array_equal(np.isnan(got), np.isnan(exp)), variant
        assert np.nanmax(np.abs(got - exp)) < 1e-3, variant
        i_same = [i for i, (a, b) in enumerate(zip(s1_ids, cand_ids)) if (a, b) == (SAME_S1, SAME_S2)]
        assert len(i_same) == 1 and abs(got[i_same[0]] - 1.0) < 1e-3, got[i_same]
    miss = np.array([b == MISS_S3 for b in cand_ids])
    miss_full = miss | np.array([a == MISS_S1_FULL for a in s1_ids])
    assert miss.sum() >= 3 and np.isnan(col["sim_e5_name"][miss]).all() and np.isnan(col["sim_e5_full"][miss_full]).all()
    assert not np.isnan(col["sim_e5_name"][~miss]).any() and not np.isnan(col["sim_e5_full"][~miss_full]).any()

    # ---- BM25: independent reference for every pair
    ref, refn = bm25_reference(tabs, {"s1_id": s1_ids, "cand_id": cand_ids, "country": cin.column("country").to_pylist()})
    np.testing.assert_allclose(col["sim_bm25_word"], ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(col["sim_bm25_word_norm"], refn, rtol=1e-5, atol=1e-5, equal_nan=True)
    pair = {(a, b): i for i, (a, b) in enumerate(zip(s1_ids, cand_ids))}
    i_same, i_ind, i_dis = pair[(SAME_S1, SAME_S2)], pair[(INDIC_S1, INDIC_S2)], pair[(DISJ_S1, DISJ_S2)]
    for i in (i_same, i_ind):  # identical query and document text: score == self-score
        assert col["sim_bm25_word"][i] > 0 and abs(col["sim_bm25_word_norm"][i] - 1.0) < 1e-5, col["sim_bm25_word_norm"][i]
    assert col["sim_bm25_word"][i_dis] == 0.0 and col["sim_bm25_word_norm"][i_dis] == 0.0
    assert not np.isnan(col["sim_bm25_word"]).any()
    assert np.nanmax(col["sim_bm25_word_norm"]) < 1.5 and np.nanmin(col["sim_bm25_word_norm"]) >= 0.0
    print(f"add_pair_scores OK: {n} pairs; e5 full/name NaN {int(np.isnan(col['sim_e5_full']).sum())}/"
          f"{int(np.isnan(col['sim_e5_name']).sum())}; bm25 mean {col['sim_bm25_word'].mean():.3f}, "
          f"norm mean {np.nanmean(col['sim_bm25_word_norm']):.3f}; identical/Indic pair norm "
          f"{col['sim_bm25_word_norm'][i_same]:.6f}/{col['sim_bm25_word_norm'][i_ind]:.6f}")


if __name__ == "__main__":
    test_add_pair_scores()
