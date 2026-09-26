"""Port of F6's P2 evaluator (p2eval.py) onto our reconstructed split/maps. polars 1.44.2 (= F6's pin) so hash/sample are identical.
_DROP approximation: lookalike target = top-p S1 under F6 f_bg_spec (F6 used v1-v2 scores, not on disk)."""
import os, numpy as np, polars as pl
W = "/home/arush/amlc_ws/agents/r2/f6plus/work"
RAW = "/home/arush/amlc_ws/raw/dataset/train"
TEST_N = {"India": 809986, "US": 663106}; SHARE = TEST_N
W_D = 2.2930537 / (1.2151 * 0.5)
def f05(tp, fp, n):
    tp, fp, n = (np.asarray(x, float) for x in (tp, fp, n)); npred = tp + fp
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(npred > 0, tp / npred, 0.); R = np.where(n > 0, tp / n, 0.)
        F = np.where(P + R > 0, 1.25 * P * R / (.25 * P + R), 0.)
    return np.where(n == 0, (npred == 0).astype(float), F)
_S1 = pl.read_parquet(f"{W}/s1train_map.parquet").rename({"entity_id": "id"})
_S1 = _S1.with_columns(pl.when(pl.col("id").hash(42) % 2 == 0).then(pl.lit("TUNE")).otherwise(pl.lit("REPORT")).alias("half"))
_HOLD = _S1.filter(pl.col("split") == "HOLD")
def _gt():
    g = pl.read_csv(f"{RAW}/train_ground_truth.tsv", separator="\t", quote_char=None, infer_schema=False)
    g = g.with_columns(pl.col("matched_entity_ids").str.split(",")).explode("matched_entity_ids").filter(pl.col("matched_entity_ids") != "")
    return g.select(pl.col("source1_entity_id").alias("s1"), pl.col("matched_entity_ids").alias("m"))
_TRUTH = _gt().join(_HOLD.select(pl.col("id").alias("s1"), "di"), on="s1").group_by("di").agg(pl.len().alias("n"))
def _keep_idx():
    keep = [_HOLD.select("di")]
    for c, n in TEST_N.items():
        oth = _S1.filter((pl.col("country") == c) & (pl.col("split") != "HOLD")).select("di")
        keep.append(oth.sample(n - _HOLD.filter(pl.col("country") == c).height, seed=42))
    return pl.concat(keep)
_KEEP = _keep_idx()
def _drop_q():
    V = pl.read_parquet("/home/arush/amlc_ws/f6/models/lgbm_us_india_f_bg_spec/v_scores.parquet", columns=["qi", "di", "p", "grp"])
    tgt = V.filter(pl.col("grp") == "D_v").sort(["qi", "p"], descending=[False, True]).unique("qi", keep="first").select("qi", "di")
    return tgt.join(_KEEP, on="di", how="anti").select("qi")
_DROP = _drop_q()
def prep(V, idx=True):
    if not idx: return V, _S1
    return V.join(_KEEP, on="di").join(_DROP, on="qi", how="anti"), _S1.join(_KEEP, on="di")
def decide_m(P, t, m=0.0, cap2=5, cap3=6):
    srt = P.sort(["qi", "p"], descending=[False, True])
    k = srt.with_columns(pl.col("p").cum_count().over("qi").alias("_k"))
    best = k.filter(pl.col("_k") == 1).join(k.filter(pl.col("_k") == 2).select("qi", pl.col("p").alias("_p2")), on="qi", how="left")
    best = best.with_columns(pl.col("_p2").fill_null(0.0)).filter((pl.col("p") >= t) & (pl.col("p") - pl.col("_p2") >= m))
    best = best.with_columns(pl.col("p").rank("ordinal", descending=True).over(["di", "src"]).alias("_r"))
    return best.filter(((pl.col("src") == 2) & (pl.col("_r") <= cap2)) | ((pl.col("src") == 3) & (pl.col("_r") <= cap3))).drop("_r", "_k", "_p2")
def per_s1_from_D(D, scored):
    D = D.join(scored.select("di"), on="di")
    agg = D.group_by("di").agg((pl.col("label") == 1).sum().alias("tp"),
                               ((pl.col("label") == 0) & (pl.col("grp") == "D_v")).sum().alias("xd"),
                               ((pl.col("label") == 0) & (pl.col("grp") == "HOLD")).sum().alias("xo"))
    return scored.select("di", "country", "half").join(_TRUTH, on="di", how="left").join(agg, on="di", how="left").fill_null(0)
def F_est(T, est, w_o, rng, R=20):
    tp, n, xd, xo = (T[c].to_numpy().astype(float) for c in ("tp", "n", "xd", "xo"))
    c = T["country"].to_numpy(); wo = np.vectorize(w_o.get)(c)
    if est == "lin": return f05(tp, W_D * xd + wo * xo, n)
    out = np.zeros((R, len(tp))); strat = np.char.add(c.astype(str), (n == 0).astype(str))
    for s in np.unique(strat):
        m = strat == s; Z = 0
        for x, w in ((xd[m], np.full(m.sum(), W_D)), (xo[m], wo[m])):
            mu, v = x.mean(), x.var()
            if v <= mu * 1.0001 or mu == 0: lam = np.full((R, m.sum()), mu)
            else:
                k = mu * mu / (v - mu); lam = rng.gamma(k + x, 1.0 / (k / mu + 1.0), size=(R, m.sum()))
            Z = Z + x + rng.poisson((w - 1) * lam)
        out[:, m] = f05(np.broadcast_to(tp[m], (R, m.sum())), Z, np.broadcast_to(n[m], (R, m.sum())))
    return out.mean(0)
class Evaluator:
    """Precomputes the IDX-shrunk V. evaluate_D(D) scores a decision set D (qi, di[, label, grp]) on HOLD S1s."""
    def __init__(self, V, idx=True, scored=None):
        self.Vx, S1x = prep(V.select("qi", "di", "src", "p", "label", "grp"), idx)
        nh = dict(_HOLD.group_by("country").len().iter_rows()); ns = dict(S1x.group_by("country").len().iter_rows())
        self.w_o = {c: ns[c] / nh[c] for c in ns}
        self.scored = _HOLD if scored is None else scored
    def evaluate_D(self, D, est="eb"):
        if "label" not in D.columns: D = D.select("qi", "di").join(self.Vx.select("qi", "di", "label", "grp"), on=["qi", "di"])
        T = per_s1_from_D(D, self.scored)
        F = F_est(T, est, self.w_o, np.random.default_rng(42))
        d = T.select("di", "country", "half").with_columns(pl.Series("F", F))
        r = {(h, c): f for h, c, f in d.group_by("half", "country").agg(pl.col("F").mean()).iter_rows()}
        out = dict(r)
        for h in ("TUNE", "REPORT"):
            out[(h, "mix")] = sum(r[(h, c)] * SHARE[c] for c in SHARE) / sum(SHARE.values())
        out["perS1"] = d
        return out
    def evaluate_rule(self, t, m=0.0, pcol="p", est="eb"):
        V = self.Vx if pcol == "p" else self.Vx.with_columns(pl.col(pcol).alias("p"))
        return self.evaluate_D(decide_m(V, t, m), est)
