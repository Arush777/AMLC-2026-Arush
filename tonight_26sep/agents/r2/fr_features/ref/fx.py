"""Shared featurisation for generator forensics: per-pair ADDRESS relation x NAME relation categories.
Pairs are (S1 record, vendor record) joined on normalised tables (norm/*.parquet)."""
import numpy as np, polars as pl
from rapidfuzz import process, fuzz
from rapidfuzz.distance import Levenshtein

R = "/data/amlc"
STOP = ["and", "of", "the", "de", "des", "du", "la", "le", "les", "et", "d", "l", "en", "a", "au", "aux", "&", "y", "an"]
ADDR_GENERIC = ["road", "street", "lane", "avenue", "drive", "floor", "near", "opposite", "opp", "sector", "plot", "house",
                "shop", "flat", "door", "building", "block", "main", "cross", "village", "post", "taluk", "district", "dist",
                "tehsil", "first", "second", "third", "ground", "south", "north", "east", "west", "new", "old", "office",
                "the", "and", "of", "number", "unit", "suite", "ste", "apt", "box", "pmb", "hno", "des", "rue", "avenue",
                "boulevard", "allee", "chemin", "place", "impasse", "route", "quai", "cours", "residence", "batiment", "appt",
                "bis", "ter", "court", "circle", "way", "place", "trail", "parkway", "highway", "boulevard", "terrace"]
NCOLS = ["entity_id", "country", "raw_name", "raw_address", "name_translit_tokens", "name_legal", "name_is_domain_form",
         "name_has_indic_script", "addr_street_number", "addr_street", "addr_city", "addr_state", "addr_district",
         "addr_numbers", "addr_tokens", "addr_localities"]
CAT_A = ["A0 vendor addr empty", "A1 same street+number", "A2 same street, other number", "A3 same street, number missing",
         "A4 vendor no street, same city", "A5 other street, same city", "A6 other city/unknown"]
CAT_N = ["N0 identical", "N1 legal-form-only diff", "N2 +1 token added", "N3 -1 token dropped", "N4 1 token typo-replaced",
         "N5 1 token replaced by different word", "N6 2+ changes, shares tokens", "N7 no shared token"]


def prep(lf: pl.LazyFrame) -> pl.LazyFrame:
    e = pl.element()
    return lf.select(NCOLS).with_columns(
        tok=pl.col("name_translit_tokens").list.eval(e.filter(~e.is_in(STOP) & (e.str.len_chars() > 0))).list.unique(maintain_order=True),
        legal=pl.col("name_legal").fill_null("").str.split(" ").list.eval(e.filter(e != "")).list.unique().list.sort().list.join(" "),
        aempty=pl.col("raw_address").fill_null("").str.strip_chars().str.len_chars() == 0,
        num=pl.col("addr_street_number").fill_null("").str.strip_chars_start("0"),
        nums=pl.col("addr_numbers").list.eval(e.str.strip_chars_start("0")),
        street=pl.col("addr_street").fill_null(""),
        city=pl.col("addr_city").fill_null(""),
        locs=pl.col("addr_localities"),
        sig=pl.col("addr_tokens").list.eval(e.filter(e.str.contains(r"^[a-z]{3,}$") & ~e.is_in(ADDR_GENERIC))).list.unique(),
        cs=pl.concat_list(pl.col("addr_city").fill_null("").str.split(" "), pl.col("addr_state").fill_null("").str.split(" "),
                          pl.col("addr_district").fill_null("").str.split(" ")),
        dom=pl.col("name_is_domain_form"), indic=pl.col("name_has_indic_script"),
    ).select("entity_id", "country", "raw_name", "raw_address", "tok", "legal", "dom", "indic", "aempty", "num", "nums",
             "street", "city", "locs", "sig", "cs")


def _typo(a: str, b: str) -> bool:
    return Levenshtein.distance(a, b) <= 1 or fuzz.ratio(a, b) >= 80


def _tt(o1, o2):
    """greedy typo-tolerant alignment of the differing tokens -> (unmatched1, unmatched2, n_matched)"""
    o2 = list(o2); u1 = []; m = 0
    for a in o1:
        best, bi = -1.0, -1
        for i, b in enumerate(o2):
            s = fuzz.ratio(a, b)
            if (s >= 80 or Levenshtein.distance(a, b) <= 1) and s > best:
                best, bi = s, i
        if bi >= 0:
            o2.pop(bi); m += 1
        else:
            u1.append(a)
    return u1, o2, m


def categorize(P: pl.DataFrame, workers: int = 2) -> pl.DataFrame:
    """P has the prep() columns suffixed _1 (S1 side) and _2 (vendor side)."""
    P = P.with_columns(
        only1=pl.col("tok_1").list.set_difference("tok_2"), only2=pl.col("tok_2").list.set_difference("tok_1"),
        ncommon=pl.col("tok_1").list.set_intersection("tok_2").list.len(),
        csu=pl.concat_list("cs_1", "cs_2"),
    ).with_columns(
        n1=pl.col("only1").list.len(), n2=pl.col("only2").list.len(),
        sig1=pl.col("sig_1").list.set_difference("csu"), sig2=pl.col("sig_2").list.set_difference("csu"),
    ).with_columns(
        sig_inter=pl.col("sig1").list.set_intersection("sig2").list.len(),
        sig_min=pl.min_horizontal(pl.col("sig1").list.len(), pl.col("sig2").list.len()),
        sig2_len=pl.col("sig2").list.len(),
    ).drop("csu", "sig_1", "sig_2", "cs_1", "cs_2")
    n = P.height
    # street similarity (fuzzy, 0-100)
    st1 = P["street_1"].to_numpy(); st2 = P["street_2"].to_numpy()
    both = (P["street_1"] != "").to_numpy() & (P["street_2"] != "").to_numpy()
    eq = both & (st1 == st2)
    ssim = np.zeros(n, dtype=np.float32); ssim[eq] = 100
    idx = np.flatnonzero(both & ~eq)
    if len(idx):
        ssim[idx] = process.cpdist(st1[idx].tolist(), st2[idx].tolist(), scorer=fuzz.ratio, workers=workers)
    # city similarity
    c1 = P["city_1"].to_numpy(); c2 = P["city_2"].to_numpy()
    cb = (P["city_1"] != "").to_numpy() & (P["city_2"] != "").to_numpy()
    ceq = cb & (c1 == c2)
    csim = np.zeros(n, dtype=np.float32); csim[ceq] = 100
    idx = np.flatnonzero(cb & ~ceq)
    if len(idx):
        csim[idx] = process.cpdist(c1[idx].tolist(), c2[idx].tolist(), scorer=fuzz.ratio, workers=workers)
    P = P.with_columns(pl.Series("street_sim", ssim), pl.Series("city_sim", csim))
    # token-replacement similarity for exactly-one-replaced rows
    one = ((P["n1"] == 1) & (P["n2"] == 1)).to_numpy()
    idx = np.flatnonzero(one)
    rsim = np.full(n, np.nan, dtype=np.float32); rlev = np.full(n, -1, dtype=np.int16)
    if len(idx):
        a = P["only1"].list.first().to_numpy()[idx].tolist(); b = P["only2"].list.first().to_numpy()[idx].tolist()
        rsim[idx] = process.cpdist(a, b, scorer=fuzz.ratio, workers=workers)
        rlev[idx] = process.cpdist(a, b, scorer=Levenshtein.distance, workers=workers)
    P = P.with_columns(pl.Series("rep_sim", rsim), pl.Series("rep_lev", rlev))
    # typo-tolerant residual (rows where both sides have differing tokens)
    need = ((P["n1"] >= 1) & (P["n2"] >= 1)).to_numpy()
    tt_n1 = P["n1"].to_numpy().astype(np.int16).copy(); tt_n2 = P["n2"].to_numpy().astype(np.int16).copy()
    tt_m = np.zeros(n, dtype=np.int16)
    idx = np.flatnonzero(need)
    if len(idx):
        o1l = P["only1"].to_list(); o2l = P["only2"].to_list()
        for i in idx:
            a, b = o1l[i], o2l[i]
            if len(a) * len(b) > 64:
                continue
            u1, u2, m = _tt(a, b)
            tt_n1[i] = len(u1); tt_n2[i] = len(u2); tt_m[i] = m
        del o1l, o2l
    P = P.with_columns(pl.Series("tt_n1", tt_n1), pl.Series("tt_n2", tt_n2), pl.Series("tt_m", tt_m))

    same_street = (pl.col("street_sim") >= 85) | (((pl.col("street_1") == "") | (pl.col("street_2") == "")) &
                                                   (pl.col("sig_min") >= 1) & (pl.col("sig_inter") >= 0.5 * pl.col("sig_min")))
    same_num = (pl.col("num_1") != "") & ((pl.col("num_1") == pl.col("num_2")) | pl.col("nums_2").list.contains(pl.col("num_1")))
    other_num = (pl.col("num_1") != "") & (pl.col("num_2") != "") & ~same_num
    v_nostreet = (pl.col("street_2") == "") & (pl.col("sig2_len") == 0)
    same_city = (pl.col("city_sim") >= 85) | ((pl.col("city_1") != "") & pl.col("locs_2").list.contains(pl.col("city_1"))) | \
                ((pl.col("city_2") != "") & pl.col("locs_1").list.contains(pl.col("city_2")))
    P = P.with_columns(same_street.alias("same_street"), same_num.alias("same_num"), other_num.alias("other_num"),
                       v_nostreet.alias("v_nostreet"), same_city.alias("same_city"))
    arel = (pl.when(pl.col("aempty_2")).then(pl.lit(CAT_A[0]))
            .when(pl.col("same_street") & pl.col("same_num")).then(pl.lit(CAT_A[1]))
            .when(pl.col("same_street") & pl.col("other_num")).then(pl.lit(CAT_A[2]))
            .when(pl.col("same_street")).then(pl.lit(CAT_A[3]))
            .when(pl.col("v_nostreet") & pl.col("same_city")).then(pl.lit(CAT_A[4]))
            .when(pl.col("same_city")).then(pl.lit(CAT_A[5]))
            .otherwise(pl.lit(CAT_A[6])))
    typo = (pl.col("rep_lev") <= 1) | (pl.col("rep_sim") >= 80)
    nrel = (pl.when((pl.col("n1") == 0) & (pl.col("n2") == 0) & (pl.col("legal_1") == pl.col("legal_2"))).then(pl.lit(CAT_N[0]))
            .when((pl.col("n1") == 0) & (pl.col("n2") == 0)).then(pl.lit(CAT_N[1]))
            .when((pl.col("n1") == 0) & (pl.col("n2") == 1)).then(pl.lit(CAT_N[2]))
            .when((pl.col("n1") == 1) & (pl.col("n2") == 0)).then(pl.lit(CAT_N[3]))
            .when((pl.col("n1") == 1) & (pl.col("n2") == 1) & typo).then(pl.lit(CAT_N[4]))
            .when((pl.col("n1") == 1) & (pl.col("n2") == 1) & (pl.col("ncommon") >= 1)).then(pl.lit(CAT_N[5]))
            .when(pl.col("ncommon") >= 1).then(pl.lit(CAT_N[6]))
            .otherwise(pl.lit(CAT_N[7])))
    # typo-tolerant name relation (differing tokens aligned when typo-like)
    tc = pl.col("ncommon") + pl.col("tt_m")
    nrel_tt = (pl.when((pl.col("tt_n1") == 0) & (pl.col("tt_n2") == 0)).then(pl.lit("T0 same tokens mod typos"))
               .when((pl.col("tt_n1") == 0) & (pl.col("tt_n2") == 1)).then(pl.lit("T1 +1 token added"))
               .when((pl.col("tt_n1") == 1) & (pl.col("tt_n2") == 0)).then(pl.lit("T2 -1 token dropped"))
               .when((pl.col("tt_n1") == 1) & (pl.col("tt_n2") == 1) & (tc >= 1)).then(pl.lit("T3 1 token replaced (diff word)"))
               .when(tc >= 1).then(pl.lit("T4 2+ changes, shares tokens"))
               .otherwise(pl.lit("T5 no shared token")))
    nos_sub = (pl.when(pl.col("dom_2")).then(pl.lit("domain/handle"))
               .when(pl.col("indic_2")).then(pl.lit("indic script"))
               .when(pl.col("tok_2").list.len() == 0).then(pl.lit("empty name"))
               .otherwise(pl.lit("other rename/acronym")))
    P = P.with_columns(arel.alias("arel"), nrel.alias("nrel"), nrel_tt.alias("nrel_tt"), nos_sub.alias("nos_sub"),
                       pl.col("only2").list.first().alias("w_add"), pl.col("only1").list.first().alias("w_drop"),
                       pl.col("only2").list.join(" ").alias("only2_s"), pl.col("only1").list.join(" ").alias("only1_s"))
    # house number shift (numeric part of first number)
    P = P.with_columns((pl.col("num_2").str.extract(r"^(\d+)").cast(pl.Int64, strict=False) -
                        pl.col("num_1").str.extract(r"^(\d+)").cast(pl.Int64, strict=False)).alias("num_shift"))
    return P


def join_pairs(pairs: pl.DataFrame, left: pl.DataFrame, right: pl.DataFrame) -> pl.DataFrame:
    """pairs(s1_id, cand_id, ...) + left prep (S1 side) + right prep (vendor side) -> suffixed frame"""
    L = left.rename({c: f"{c}_1" for c in left.columns if c != "entity_id"}).rename({"entity_id": "s1_id"})
    Rr = right.rename({c: f"{c}_2" for c in right.columns if c != "entity_id"}).rename({"entity_id": "cand_id"})
    return pairs.join(L, on="s1_id", how="left").join(Rr, on="cand_id", how="left")


KEEP = ["s1_id", "cand_id", "country_1", "arel", "nrel", "nrel_tt", "nos_sub", "w_add", "w_drop", "only1_s", "only2_s",
        "n1", "n2", "ncommon", "tt_n1", "tt_n2", "tt_m", "rep_sim", "rep_lev", "street_sim", "city_sim", "same_street",
        "same_num", "other_num", "v_nostreet", "same_city", "num_1", "num_2", "num_shift", "legal_1", "legal_2", "dom_2", "indic_2"]
