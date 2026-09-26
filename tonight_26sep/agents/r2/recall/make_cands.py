"""Final-zip candidate_pairs.tsv = union of per-route STAGE-1 SURVIVORS (every route's matcher only ever decides among these):
  US/IN  F6 route : F6 retrieval lists (e5-small-ft top-20, 0.15 margin) -> stage-1 = F6 bge-reranker-v2-m3 listwise pnull
                    (exp(ce)/(sum_list exp(ce)+1), computed on the full list) >= TAU, plus the top-3 bge candidates of
                    combiner-A zone records (the pairs Qwen3.5 scores).                                   [--usin f6cascade]
  France F6 route : F6 France lists (canonicalised retrieval) as listed in F6's own candidate_pairs.tsv [--fr f6lists]
                    (F6's core-reranker test pnull is not on disk; if provided via --fr-core qi,di,ce parquet the same
                    pnull >= TAU prune is applied).
  France our route: our w50 lists -> stage-1 dense LightGBM cal > 1e-3 = the LLM-scored subset (fv2 table, mx_llm non-null),
                    only needed because the 'fill' rule consumes v2 decisions                        [--fr-ours llm|none]
  Exact-key blocks: R4 (empty-address vendor, name core unique among the country's S1) and key A (one-token OOV name at the
                    exact address of exactly one S1), France only (where those rules are applied).
Then asserts matching_results pairs <= candidates and prints per-country counts.
usage: make_cands.py --matching FINAL.tsv --out candidate_pairs.tsv [--tau 1e-4] [--fr f6lists] [--fr-ours llm] [--no-zone3]"""
import argparse, os, polars as pl
from base import *
ap = argparse.ArgumentParser(); ap.add_argument("--matching", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--tau", type=float, default=1e-4); ap.add_argument("--fr", default="f6lists"); ap.add_argument("--fr-core", default=None)
ap.add_argument("--fr-ours", default="llm"); ap.add_argument("--no-zone3", action="store_true"); ap.add_argument("--write-parquet", default=None)
a = ap.parse_args()
M = f"{W}/f6/models"
cty = pl.read_parquet(f"{R}/work/test_s1.parquet", columns=["s1", "country"])
dm = pl.read_parquet(f"{R}/work/test_dmap.parquet"); qm = pl.read_parquet(f"{R}/work/test_qmap.parquet")
def listwise(C):
    return C.with_columns(r=pl.col("ce").rank("ordinal", descending=True).over("qi"), pn=(pl.col("ce").exp() / (pl.col("ce").exp().sum().over("qi") + 1.0)))
parts = []
# --- US/IN: F6 lists + bge listwise stage-1
T = listwise(pl.read_parquet(f"{M}/reranker_bgerr_full/test_ce.parquet")).join(dm, on="di").join(cty, on="s1").filter(pl.col("country") != "france")
if not a.no_zone3:
    z = T.sort(["qi", "pn"], descending=[False, True]).with_columns(k=pl.col("pn").cum_count().over("qi"))
    z = z.filter(pl.col("k") == 1).select("qi", pn1="pn").join(z.filter(pl.col("k") == 2).select("qi", pn2="pn"), on="qi", how="left").with_columns(pl.col("pn2").fill_null(0.0))
    z = z.filter(((pl.col("pn1") >= 0.001) & (pl.col("pn1") < 0.999)) | ((pl.col("pn1") >= 0.3) & (pl.col("pn1") - pl.col("pn2") < 0.5))).select("qi", zone=pl.lit(True))
    T = T.join(z, on="qi", how="left").with_columns(pl.col("zone").fill_null(False))
    keep = (pl.col("pn") >= a.tau) | (pl.col("zone") & (pl.col("r") <= 3))
else:
    keep = pl.col("pn") >= a.tau
U = T.filter(keep).join(qm, on="qi").select("s1", "v", src=pl.lit("usin_f6_stage1"))
parts.append(U)
# --- France
FR = cty.filter(pl.col("country") == "france").select("s1")
if a.fr == "f6lists":
    if a.fr_core:
        Cc = listwise(pl.read_parquet(a.fr_core)).filter(pl.col("pn") >= a.tau).join(dm, on="di").join(qm, on="qi").join(FR, on="s1", how="semi")
        parts.append(Cc.select("s1", "v", src=pl.lit("fr_f6_stage1")))
    else:
        parts.append(pl.read_parquet(f"{R}/work/f6_cands.parquet").join(FR, on="s1", how="semi").select("s1", "v", src=pl.lit("fr_f6_lists")))
if a.fr_ours == "llm":
    O = pl.scan_parquet(f"{W}/fv2/tables/cands_fr_test_mx_ce_q35.parquet").filter(pl.col("mx_llm").is_not_null()).select(s1=s1i("s1_id"), v=vi("cand_id")).collect()
    parts.append(O.with_columns(src=pl.lit("fr_ours_stage1")))
KA = pl.read_parquet(f"{R}/work/keyA_test_af.parquet").filter((pl.col("country") == "france") & (pl.col("ntok") == 1) & pl.col("num_sub")).select("s1", "v", src=pl.lit("fr_keyA"))
B0 = pl.read_parquet(f"{R}/work/keyBCD_test.parquet").filter((pl.col("country") == "france") & (pl.col("key") == "B0")).select("s1", "v", src=pl.lit("fr_keyR4"))
parts += [KA, B0]
C = pl.concat(parts)
src_counts = C.group_by("src").len().sort("src")
C = C.group_by("s1", "v").agg(pl.col("src").sort().str.join("+"))
# --- check matches <= candidates
m = pl.read_csv(a.matching, separator="\t", quote_char=None, infer_schema=False).with_columns(pl.col("matched_entity_ids").fill_null(""))
mp = m.filter(pl.col("matched_entity_ids") != "").select(s1=s1i("source1_entity_id"), v=pl.col("matched_entity_ids").str.split(",")).explode("v").with_columns(v=vi("v"))
miss = mp.join(C, on=["s1", "v"], how="anti").join(cty, on="s1")
print("stage-1 parts:", dict(src_counts.iter_rows()))
st = C.join(cty, on="s1").group_by("country").agg(pairs=pl.len()).join(cty.group_by("country").agg(nS1=pl.len()), on="country").join(
     mp.join(cty, on="s1").group_by("country").agg(matched=pl.len()), on="country").join(miss.group_by("country").agg(matched_not_in_cands=pl.len()), on="country", how="left").fill_null(0)
st = st.with_columns(cands_per_S1=pl.col("pairs") / pl.col("nS1")).sort("country")
print(st); tot = C.height / cty.height
print(f"TOTAL candidate pairs {C.height:,} = {tot:.3f} per S1; matched pairs {mp.height:,}; matched NOT in candidates {miss.height:,}")
if miss.height:
    print("examples of matched-not-in-candidates:", miss.head(5).to_dicts())
if a.write_parquet:
    C.write_parquet(a.write_parquet)
# --- TSV in test_source1 order
s1o = pl.read_csv(f"{W}/raw/dataset/test/test_source1.tsv", separator="\t", quote_char=None, infer_schema=False, columns=["entity_id"]).with_row_index("_r")
g = C.with_columns(cid=v2str("v")).sort("s1", "cid").group_by("s1", maintain_order=True).agg(candidate_entity_ids=pl.col("cid").str.join(","))
out = s1o.with_columns(s1=s1i("entity_id")).join(g, on="s1", how="left").sort("_r").select(source1_entity_id="entity_id", candidate_entity_ids=pl.col("candidate_entity_ids").fill_null(""))
out.write_csv(a.out, separator="\t", quote_style="never")
print("wrote", a.out, out.height, "rows")
