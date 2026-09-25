"""Fill the administrative region (addr_state) the same way in every country, so "region agrees" means the
same thing in the training countries and in an unseen one.

1. France: a vendor that names a département but no région gets the département's région
   (French S1 always carry a région; 32% of French vendors carry only a département).
2. All countries: a record with a city but no region gets the region that the Source-1 reference list
   of the same split uses for that city (majority >= 90%, >= 5 S1 records). Label-free: it only reads
   the clean reference table, like the IDF tables already do.

Usage: region_fill.py NORM_DIR OUT_DIR   (processes s1,s2,s3 with s1 as reference and t1,t2,t3 with t1)
"""
import os
import sys

import polars as pl

DEP2REG = {}
for reg, deps in {
    "auvergne rhone alpes": "ain|allier|ardeche|cantal|drome|isere|loire|haute loire|puy de dome|rhone|savoie|haute savoie",
    "bourgogne franche comte": "cote dor|doubs|jura|nievre|haute saone|saone et loire|yonne|territoire de belfort",
    "bretagne": "cotes darmor|finistere|ille et vilaine|morbihan",
    "centre val de loire": "cher|eure et loir|indre|indre et loire|loir et cher|loiret",
    "corse": "corse du sud|haute corse",
    "grand est": "ardennes|aube|marne|haute marne|meurthe et moselle|meuse|moselle|bas rhin|haut rhin|vosges",
    "hauts de france": "aisne|nord|oise|pas de calais|somme",
    "ile de france": "paris|seine et marne|yvelines|essonne|hauts de seine|seine saint denis|val de marne|val doise",
    "normandie": "calvados|eure|manche|orne|seine maritime",
    "nouvelle aquitaine": "charente|charente maritime|correze|creuse|dordogne|gironde|landes|lot et garonne|"
                          "pyrenees atlantiques|deux sevres|vienne|haute vienne",
    "occitanie": "ariege|aude|aveyron|gard|haute garonne|gers|herault|lot|lozere|hautes pyrenees|"
                 "pyrenees orientales|tarn|tarn et garonne",
    "pays de la loire": "loire atlantique|maine et loire|mayenne|sarthe|vendee",
    "provence alpes cote dazur": "alpes de haute provence|hautes alpes|alpes maritimes|bouches du rhone|var|vaucluse",
}.items():
    for d in deps.split("|"):
        DEP2REG[d] = reg


def _ck():
    return pl.col("country").cast(pl.Utf8).str.to_lowercase()


def fill_departement(df: pl.DataFrame) -> pl.DataFrame:
    st = pl.col("addr_state").fill_null("")
    reg = pl.col("addr_district").fill_null("").replace_strict(DEP2REG, default="")
    return df.with_columns(pl.when((_ck() == "france") & (st == "") & (reg != "")).then(reg)
                           .otherwise(pl.col("addr_state")).alias("addr_state"))


def city_map(s1: pl.DataFrame) -> pl.DataFrame:
    g = (s1.filter((pl.col("addr_state").fill_null("") != "") & (pl.col("addr_city").fill_null("") != ""))
           .group_by(_ck().alias("ck"), "addr_city", "addr_state").len())
    tot = g.group_by("ck", "addr_city").agg(pl.col("len").sum().alias("tot"))
    return (g.join(tot, on=["ck", "addr_city"]).sort("len", descending=True).unique(["ck", "addr_city"], keep="first")
             .filter((pl.col("len") / pl.col("tot") >= 0.9) & (pl.col("tot") >= 5))
             .select("ck", "addr_city", pl.col("addr_state").alias("_city_state")))


def fill_from_city(df: pl.DataFrame, cmap: pl.DataFrame) -> pl.DataFrame:
    out = df.with_columns(_ck().alias("ck")).join(cmap, on=["ck", "addr_city"], how="left")
    out = out.with_columns(pl.when(pl.col("addr_state").fill_null("") == "").then(pl.col("_city_state"))
                           .otherwise(pl.col("addr_state")).fill_null(pl.col("addr_state")).alias("addr_state"))
    return out.drop("ck", "_city_state").select(df.columns)


def main(src: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    for ref, tabs in (("s1", ("s1", "s2", "s3")), ("t1", ("t1", "t2", "t3"))):
        s1 = fill_departement(pl.read_parquet(f"{src}/{ref}.parquet"))
        cmap = city_map(s1)
        for t in tabs:
            df = pl.read_parquet(f"{src}/{t}.parquet")
            before = df.select(_ck().alias("ck"), (pl.col("addr_state").fill_null("") == "").alias("m"))
            new = fill_from_city(fill_departement(df), cmap)
            after = new.select((pl.col("addr_state").fill_null("") == "").alias("m2"))
            rep = pl.concat([before, after], how="horizontal").group_by("ck").agg(
                n=pl.len(), missing_before=pl.col("m").mean().round(4), missing_after=pl.col("m2").mean().round(4)).sort("ck")
            print(t, rep.rows(), flush=True)
            new.write_parquet(f"{dst}/{t}.parquet")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
