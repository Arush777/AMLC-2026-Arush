"""How often does a Frenchified pair keep the same French street / city, by label (records with an address only)?"""
import re, polars as pl
d = pl.read_parquet('/data/amlc/ce/train_pairs_fr.parquet')
def street(t):
    a = t.split(' | ', 1)[1] if ' | ' in t else ''
    m = re.search(r"(?:Rue|Avenue|Allée|Boulevard|Impasse|Route|Place|Chemin|Cours|Quai|Square|R\.?|Av\.?|Ave|All\.|Bd|Bld|Imp\.?|Rte\.?|Pl\.|Ch\.|Chem\.|Crs|Qu\.|Sq\.)\s+([^,]+)", a, re.I)
    return (m.group(1).strip().lower() if m else None), a
rows = []
for a, b, y in zip(d['text_a'].to_list(), d['text_b'].to_list(), d['label'].to_list()):
    sa, _ = street(a); sb, ab = street(b)
    if ab and sa and sb: rows.append((y, sa[:6] == sb[:6]))
import collections
c = collections.Counter(rows)
for y in (1, 0): n = c[(y, True)] + c[(y, False)]; print(f"label {y}: pairs with both streets {n:,}, same French street {c[(y, True)] / max(n, 1):.3f}")
