"""Describe French record formats in the test tables (format study only; no labels exist): S1 vs vendor addresses,
street-type spellings, region/departement usage, legal forms, name vocabulary."""
import re, collections, polars as pl
R = '/data/amlc'
s1 = pl.read_parquet(f'{R}/parquet/t1.parquet').filter(pl.col('country') == 'France')
v = pl.concat([pl.read_parquet(f'{R}/parquet/{t}.parquet') for t in ('t2', 't3')]).filter(pl.col('country') == 'France')
print('France S1', s1.height, 'vendors', v.height)
for nm, d in (('S1', s1), ('VENDOR', v)):
    print(f'\n== {nm} samples'); [print('  ', r['business_name'], '|', r['business_address']) for r in d.sample(14, seed=3).iter_rows(named=True)]
def first_type(a):
    m = re.search(r'\d+\s*(?:bis|ter|[A-Za-z])?\s*,?\s*([A-Za-zÀ-ÿ\.]+)', a or ''); return m.group(1) if m else None
for nm, d in (('S1', s1), ('VENDOR', v)):
    c = collections.Counter(first_type(a) for a in d['business_address'].to_list()); print(f'\n== {nm} street-type tokens after the number:', c.most_common(40))
REG = ['Hauts-de-France', 'Nouvelle-Aquitaine', 'Pays de la Loire']; DEP = ['Nord', 'Pas-de-Calais', 'Gironde', 'Loire-Atlantique']
for nm, d in (('S1', s1), ('VENDOR', v)):
    A = [a or '' for a in d['business_address'].to_list()]
    print(f'== {nm}: has region {sum(any(r.lower() in a.lower() for r in REG) for a in A)/len(A):.2f} | has departement {sum(any(re.search(r"\b"+re.escape(x.lower())+r"\b", a.lower()) for x in DEP) for a in A)/len(A):.2f} | empty {sum(not a.strip() for a in A)/len(A):.3f} | upper {sum(a.isupper() for a in A)/len(A):.2f} | N° {sum("n°" in a.lower() or "no " in a.lower() for a in A)/len(A):.3f} | # {sum("#" in a for a in A)/len(A):.3f}')
for nm, d in (('S1', s1), ('VENDOR', v)):
    c = collections.Counter(t for n in d['business_name'].to_list() for t in re.findall(r"[A-Za-zÀ-ÿ\.\(\)&']+", n or '') if t.upper().replace('.', '') in {'SARL','SAS','SASU','EURL','SA','SCI','ETS','(FRANCE)','FRANCE','CIE','&','FILS'} or t.upper().replace('.','') in {'SARL','SAS'})
    print(f'== {nm} legal/extra tokens:', c.most_common(20))
w = collections.Counter(t.lower() for n in s1['business_name'].to_list() for t in re.findall(r"[A-Za-zÀ-ÿ]+", n or ''))
print('\n== S1 name vocabulary: distinct', len(w), 'top', w.most_common(60))
