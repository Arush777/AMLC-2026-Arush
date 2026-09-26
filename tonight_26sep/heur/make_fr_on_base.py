"""Apply the submission-#1 France rules to ANY France base selection and write France rows ready for build_full.py.
Usage: make_fr_on_base.py NAME BASE_SEL.parquet(s1_id,cand_id) OUT_FR.tsv
Rules: R1 (decoy-only word + house number +k on the same street: remove), R1b (decoy-only word added at any address: remove),
R4 (no-address vendor whose core name matches exactly one France S1: add), Key A (invented one-word brand at an address held by
one S1: add), FILL (same address, only noise words added: add), DEV ("developpement" copies: add).
Existing selections win vendor conflicts; one parent per vendor; caps 5 S2 / 6 S3 / 11 per S1 (additions dropped first)."""
import sys, os, glob, subprocess, polars as pl
H = '/home/arush/amlc_ws'; HE = f'{H}/heur'; k = ['s1_id', 'cand_id']
name, base_path, out = sys.argv[1:4]
subprocess.run([os.path.expanduser('~/amlc_cpu/bin/python'), f'{HE}/fr_heur.py', f'{name}={base_path}'], check=True, cwd=HE,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
tag = lambda d, r, a: d.select(k).unique().with_columns(pl.lit(r).alias('rule'), pl.lit(a).alias('act'))
base = pl.read_parquet(base_path).select(k).unique()
ch = pl.read_parquet(f'{HE}/out/{name}_changes.parquet').filter(pl.col('rule').is_in(['R1_decoyword_shift', 'R4_unique_emptyaddr'])).select(*k, 'rule', 'act')
# R1b: the vendor's name core adds a decoy-only word (India analog: selected hits 0% true)
DEC = ['international', 'participations', 'holding', 'distribution', 'snc']
nm = lambda t: pl.read_parquet(f'{H}/blocks/norm/{t}.parquet', columns=['entity_id', 'name_core', 'country']).filter(pl.col('country') == 'france')
b = base.join(nm('t1').select(pl.col('entity_id').alias('s1_id'), pl.col('name_core').alias('n1')), on='s1_id', how='left') \
        .join(pl.concat([nm('t2'), nm('t3')]).select(pl.col('entity_id').alias('cand_id'), pl.col('name_core').alias('n2')), on='cand_id', how='left')
b = b.with_columns(pl.col('n2').fill_null('').str.split(' ').list.set_difference(pl.col('n1').fill_null('').str.split(' ')).alias('added'))
r1b = tag(b.filter(pl.col('added').list.eval(pl.element().is_in(DEC)).list.any()), 'R1b', 'remove')
R = f'{H}/agents/r2/recall/out/'
ka = tag(pl.concat([pl.read_parquet(f).select(k) for f in glob.glob(R + 'adds_*_all_nonselected.parquet') if 'sim60' not in f]), 'KA', 'add')
fill = tag(pl.read_parquet(f'{HE}/out/fill_adds.parquet'), 'FILL', 'add')
dev = tag(pl.read_parquet(f'{HE}/out/dev_adds.parquet'), 'DEV', 'add')
allch = pl.concat([ch, r1b, ka, fill, dev]); allch.write_parquet(f'{HE}/out/{name}_changes_all.parquet')
rm = allch.filter(pl.col('act') == 'remove').select(k).unique()
ad = allch.filter(pl.col('act') == 'add').select(*k, 'rule').unique(k, keep='first')
new = pl.concat([base.join(rm, on=k, how='anti').with_columns(pl.lit(0).alias('_pri'), pl.lit('base').alias('rule')),
                 ad.join(base, on=k, how='anti').join(rm, on=k, how='anti').with_columns(pl.lit(1).alias('_pri'))], how='diagonal')
new = new.sort('_pri', maintain_order=True).unique('cand_id', keep='first', maintain_order=True)
new = new.with_columns(pl.col('cand_id').str.slice(0, 2).alias('src')).sort('_pri', maintain_order=True) \
         .with_columns(pl.int_range(pl.len()).over('s1_id', 'src').alias('rs'))
new = new.filter(((pl.col('src') == 'S2') & (pl.col('rs') < 5)) | ((pl.col('src') == 'S3') & (pl.col('rs') < 6)))
new = new.sort('_pri', maintain_order=True).with_columns(pl.int_range(pl.len()).over('s1_id').alias('r')).filter(pl.col('r') < 11)
new.group_by('s1_id').agg(pl.col('cand_id').sort().str.join(',').alias('matched_entity_ids')).rename({'s1_id': 'source1_entity_id'}) \
   .write_csv(out, separator='\t', quote_style='never')
rmc = allch.filter(pl.col('act') == 'remove').join(base, on=k, how='semi').group_by('rule').len().sort('rule').to_dicts()
print(f'{out}: base {base.height:,} -> {new.height:,} pairs; removed {rmc}; kept additions',
      new.filter(pl.col('_pri') == 1).group_by('rule').len().sort('rule').to_dicts(),
      f'; pairs/S1 {new.height / 259452:.4f}; empty S1 {1 - new["s1_id"].n_unique() / 259452:.4f}')
