"""Build the final zip's output/candidate_pairs.tsv as a CASCADE: union of every route's stage-1 survivors + exact-key blocks.

Routes (a route's matcher only ever decides among its survivors; features were computed on the full retrieval list first):
  seen countries (US/India), F6 route: F6 retrieval lists -> stage-1 = F6's listwise bge-reranker-v2-m3 score on the full
      list, pnull = exp(ce) / (sum_list exp(ce) + 1); keep pnull >= TAU, plus the top-3 bge candidates of combiner-A "zone"
      records (top-1 pnull in [0.001, 0.999) or (pnull1 >= 0.3 and pnull1 - pnull2 < 0.5)) = the pairs Qwen3.5 scores.
  unseen country (France), F6 route: with --fr-core (qi, di, ce of F6's core-name reranker on its canonical France lists)
      the same pnull >= TAU prune; without it, F6's France lists exactly as F6 listed them (--f6-cands).
  unseen country, our route (only needed when a rule consumes our France decisions, e.g. the 'fill' rule): w50 lists ->
      stage-1 dense LightGBM cal > 1e-3 = the rows that carry an LLM score in our France table (--ours-fr-table).
  exact-key blocks (unseen country; used by rules R4 and key A):
      R4: vendor with empty raw address whose name_core equals the name_core of exactly one S1 of the country;
      A : vendor name_core = ONE token absent from the country's S1 name-token vocabulary (not domain form, not Indic
          script), exact address key (city|street|number) equal to that of exactly one S1, vendor address numbers
          subset of that S1's address numbers.
Checks every pair of --matching is inside the candidates (exit 1 otherwise) and prints per-country candidates per S1.
Indices: qi = row of concat(test_source2, test_source3), di = row of test_source1 (F6 convention, verified).

usage: python build_candidate_pairs.py --matching output/matching_results.tsv --out output/candidate_pairs.tsv \
         [--tau 1e-4] [--fr-core fr_core_test_ce.parquet] [--no-ours-fr] [--no-zone3]
"""
import argparse, json, sys, time
import polars as pl

H = "/home/arush/amlc_ws"
ap = argparse.ArgumentParser()
ap.add_argument("--matching", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tau", type=float, default=1e-4)
ap.add_argument("--raw-test", default=f"{H}/raw/dataset/test"); ap.add_argument("--raw-train-s1", default=f"{H}/raw/dataset/train/train_source1.tsv")
ap.add_argument("--norm", default=f"{H}/f2/norm_v2")
ap.add_argument("--bge-test-ce", default=f"{H}/f6/models/reranker_bgerr_full/test_ce.parquet")
ap.add_argument("--f6-cands", default=f"{H}/amlc-scored/v2_F6_0.98725/team_submission.zip")
ap.add_argument("--fr-core", default=None)
ap.add_argument("--ours-fr-table", default=f"{H}/fv2/tables/cands_fr_test_mx_ce_q35.parquet"); ap.add_argument("--no-ours-fr", action="store_true")
ap.add_argument("--no-zone3", action="store_true"); ap.add_argument("--stats", default=None)
a = ap.parse_args()
t0 = time.time()
log = lambda *x: print(f"[{time.time() - t0:6.1f}s]", *x, flush=True)
rd = lambda p, cols: pl.read_csv(p, separator="\t", quote_char=None, infer_schema=False, columns=cols)

# ---- indices, countries (open set: "seen" = countries with training labels)
s1 = rd(f"{a.raw_test}/test_source1.tsv", ["entity_id", "country"]).with_row_index("di").with_columns(pl.col("di").cast(pl.Int32), ctry=pl.col("country").str.to_lowercase())
q = pl.concat([rd(f"{a.raw_test}/test_source2.tsv", ["entity_id"]), rd(f"{a.raw_test}/test_source3.tsv", ["entity_id"])]).with_row_index("qi").with_columns(pl.col("qi").cast(pl.Int32))
seen = set(rd(a.raw_train_s1, ["country"])["country"].str.to_lowercase().unique().to_list())
s1 = s1.with_columns(seen=pl.col("ctry").is_in(list(seen)))
log(f"S1 {s1.height:,}, vendors {q.height:,}, seen countries {sorted(seen)}, unseen {sorted(set(s1['ctry'].unique()) - seen)}")
ids = lambda df: df.join(s1.select("di", s1_id="entity_id", ctry="ctry", seen="seen"), on="di").join(q.select("qi", cand_id="entity_id"), on="qi")

def listwise(C):
    return C.with_columns(r=pl.col("ce").rank("ordinal", descending=True).over("qi"),
                          pn=(pl.col("ce").exp() / (pl.col("ce").exp().sum().over("qi") + 1.0)))

parts = []
# ---- seen countries: F6 lists + bge listwise stage-1 (+ zone top-3)
T = ids(listwise(pl.read_parquet(a.bge_test_ce, columns=["qi", "di", "ce"]))).filter(pl.col("seen"))
keep = pl.col("pn") >= a.tau
if not a.no_zone3:
    z = T.sort(["qi", "pn"], descending=[False, True]).with_columns(k=pl.col("pn").cum_count().over("qi"))
    z = z.filter(pl.col("k") == 1).select("qi", pn1="pn").join(z.filter(pl.col("k") == 2).select("qi", pn2="pn"), on="qi", how="left").with_columns(pl.col("pn2").fill_null(0.0))
    z = z.filter(((pl.col("pn1") >= 0.001) & (pl.col("pn1") < 0.999)) | ((pl.col("pn1") >= 0.3) & (pl.col("pn1") - pl.col("pn2") < 0.5))).select("qi", zone=pl.lit(True))
    T = T.join(z, on="qi", how="left").with_columns(pl.col("zone").fill_null(False))
    keep = keep | (pl.col("zone") & (pl.col("r") <= 3))
parts.append(T.filter(keep).select("s1_id", "cand_id", src=pl.lit("seen_f6_stage1")))
log(f"seen-country F6 lists {T.height:,} pairs -> survivors {parts[-1].height:,}")
del T
UNSEEN = s1.filter(~pl.col("seen")).select(s1_id="entity_id")
# ---- unseen country: F6 route
if a.fr_core:
    Cc = ids(listwise(pl.read_parquet(a.fr_core, columns=["qi", "di", "ce"]))).filter(~pl.col("seen") & (pl.col("pn") >= a.tau))
    parts.append(Cc.select("s1_id", "cand_id", src=pl.lit("unseen_f6_stage1")))
else:
    if a.f6_cands.endswith(".zip"):
        import zipfile, io
        with zipfile.ZipFile(a.f6_cands) as zf:
            raw = zf.read("team_submission/output/candidate_pairs.tsv")
        L = pl.read_csv(io.BytesIO(raw), separator="\t", quote_char=None, infer_schema=False); del raw
    else:
        L = pl.read_csv(a.f6_cands, separator="\t", quote_char=None, infer_schema=False)
    L = L.rename({"source1_entity_id": "s1_id"}).join(UNSEEN, on="s1_id", how="semi").filter(pl.col("candidate_entity_ids").fill_null("") != "")
    L = L.select("s1_id", cand_id=pl.col("candidate_entity_ids").str.split(",")).explode("cand_id")
    parts.append(L.select("s1_id", "cand_id", src=pl.lit("unseen_f6_lists")))
log(f"unseen-country F6 route pairs {parts[-1].height:,}")
# ---- unseen country: our route (stage-1 survivors = LLM-scored rows)
if not a.no_ours_fr:
    O = pl.scan_parquet(a.ours_fr_table).filter(pl.col("mx_llm").is_not_null()).select("s1_id", "cand_id").collect().join(UNSEEN, on="s1_id", how="semi")
    parts.append(O.with_columns(src=pl.lit("unseen_ours_stage1")))
    log(f"unseen-country our-route survivors {O.height:,}")
# ---- exact-key blocks (unseen country)
def recs(t, s1side):
    nz = lambda c: pl.col(c).is_not_null() & (pl.col(c).str.len_chars() > 0)
    d = pl.scan_parquet(f"{a.norm}/{t}.parquet").filter(pl.col("country").str.to_lowercase().is_in(list(set(s1["ctry"].unique()) - seen))).select(
        "entity_id", ctry=pl.col("country").str.to_lowercase(), core=pl.col("name_core").fill_null(""),
        ct=pl.col("name_core").fill_null("").str.split(" ").list.eval(pl.element().filter(pl.element().str.len_chars() > 0)),
        dom="name_is_domain_form", indic="name_has_indic_script",
        aempty=(pl.col("raw_address").fill_null("").str.strip_chars().str.len_chars() == 0),
        nums=pl.col("raw_address").fill_null("").str.extract_all(r"\d+").list.eval(pl.element().str.strip_chars_start("0")).list.eval(pl.element().filter(pl.element() != "")).list.unique(),
        key=pl.when(nz("addr_street_number") & nz("addr_street") & nz("addr_city")).then(pl.concat_str([pl.col("country").str.to_lowercase(), "addr_city", "addr_street", "addr_street_number"], separator="|")))
    return d.collect()
S = recs("t1", True); V = pl.concat([recs("t2", False), recs("t3", False)])
u = S.filter(pl.col("core") != "").group_by("ctry", "core").agg(n=pl.len(), s1_id=pl.col("entity_id").first()).filter(pl.col("n") == 1)
R4 = V.filter(pl.col("aempty") & (pl.col("core") != "")).join(u, on=["ctry", "core"]).select("s1_id", cand_id="entity_id")
vocab = S.select("ctry", tok=pl.col("ct")).explode("tok").drop_nulls().unique().with_columns(inv=pl.lit(True))
oov = V.select("entity_id", "ctry", tok=pl.col("ct")).explode("tok").drop_nulls().join(vocab, on=["ctry", "tok"], how="left").group_by("entity_id").agg(oov=pl.col("inv").is_null().all(), ntok=pl.len())
k1 = S.filter(pl.col("key").is_not_null()).group_by("key").agg(n=pl.len(), s1_id=pl.col("entity_id").first(), nums1=pl.col("nums").first()).filter(pl.col("n") == 1)
KA = V.join(oov, on="entity_id").filter(pl.col("oov") & (pl.col("ntok") == 1) & ~pl.col("dom") & ~pl.col("indic") & pl.col("key").is_not_null()).join(k1, on="key")
KA = KA.filter(pl.col("nums").list.set_difference(pl.col("nums1")).list.len() == 0).select("s1_id", cand_id="entity_id")
parts += [R4.with_columns(src=pl.lit("key_R4")), KA.with_columns(src=pl.lit("key_A"))]
log(f"exact-key blocks: R4 {R4.height:,}, key A {KA.height:,}")
# ---- union + coverage check
C = pl.concat(parts).group_by("s1_id", "cand_id").agg(pl.col("src").sort().str.join("+"))
m = rd(a.matching, None).with_columns(pl.col("matched_entity_ids").fill_null(""))
mp = m.filter(pl.col("matched_entity_ids") != "").select(s1_id="source1_entity_id", cand_id=pl.col("matched_entity_ids").str.split(",")).explode("cand_id")
miss = mp.join(C, on=["s1_id", "cand_id"], how="anti")
st = C.join(s1.select(s1_id="entity_id", ctry="ctry"), on="s1_id").group_by("ctry").agg(pairs=pl.len()).join(
    s1.group_by("ctry").agg(nS1=pl.len()), on="ctry").with_columns(per_S1=pl.col("pairs") / pl.col("nS1")).sort("ctry")
stats = {"per_country": {r["ctry"]: {"pairs": r["pairs"], "per_S1": round(r["per_S1"], 3)} for r in st.iter_rows(named=True)},
         "total_pairs": C.height, "per_S1": round(C.height / s1.height, 3), "matched_pairs": mp.height, "matched_not_in_candidates": miss.height,
         "parts": {k: v for k, v in pl.concat(parts).group_by("src").len().iter_rows()}, "tau": a.tau}
log(json.dumps(stats))
if a.stats:
    json.dump(stats, open(a.stats, "w"), indent=1)
# ---- write in test_source1 order
g = C.sort("s1_id", "cand_id").group_by("s1_id", maintain_order=True).agg(candidate_entity_ids=pl.col("cand_id").str.join(","))
out = s1.select("di", source1_entity_id="entity_id").join(g, left_on="source1_entity_id", right_on="s1_id", how="left").sort("di") \
        .select("source1_entity_id", pl.col("candidate_entity_ids").fill_null(""))
out.write_csv(a.out, separator="\t", quote_style="never")
log(f"wrote {a.out}: {out.height:,} rows")
if miss.height:
    log(f"ERROR: {miss.height:,} matched pairs are not in the candidates, e.g. {miss.head(5).to_dicts()}"); sys.exit(1)
