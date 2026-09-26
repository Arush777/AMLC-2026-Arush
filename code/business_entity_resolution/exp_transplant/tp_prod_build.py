"""exp26/transplant: build the France transplant training file for the production cross-encoder from the US->France and
India->France transplants of ce/train_pairs.parquet (S1 outside the 300k evaluated universe), keeping only pairs whose
forensics cell (address relation x typo-tolerant name relation) survived the transplant (tp_fidfilter.py).
Checks that P(true | source cell) is unchanged by the filter. Output prod/extra_fr.parquet."""
import polars as pl
O = '/data/amlc/exp26/transplant/prod'
parts = []
for tag, f, fid in (('tp_fr_us', 'tp_us2fr', 'fid_us2fr_all'), ('tp_fr_in', 'tp_in2fr_s', 'fid_in2fr_s_all')):
    d = pl.read_parquet(f'{O}/{f}.parquet', columns=['s1_id', 'cand_id', 'label', 'split', 'text_a', 'text_b'])
    q = pl.read_parquet(f'{O}/{fid}.parquet').select('s1_id', 'cand_id', 'arel_s', 'tt_s', 'cell_ok', 'shift_ok')
    d = d.join(q, on=['s1_id', 'cand_id'], how='left')
    k = d.filter(pl.col('cell_ok') & pl.col('shift_ok'))
    print(tag, 'all', d.height, 'P(true)', round(d['label'].mean(), 4), '| kept', k.height, round(k.height / d.height, 4), 'P(true)', round(k['label'].mean(), 4))
    a = d.group_by('arel_s', 'tt_s').agg(pl.len().alias('n_all'), pl.col('label').mean().round(4).alias('p_all'))
    b = k.group_by('arel_s', 'tt_s').agg(pl.len().alias('n_kept'), pl.col('label').mean().round(4).alias('p_kept'))
    print(a.join(b, on=['arel_s', 'tt_s'], how='left').sort('n_all', descending=True).head(12))
    parts.append(k.select('s1_id', 'cand_id', 'label', 'split', 'text_a', 'text_b').with_columns(pl.lit(tag).alias('src')))
x = pl.concat(parts).sample(fraction=1.0, shuffle=True, seed=2026)
x.write_parquet(f'{O}/extra_fr.parquet')
print('extra_fr', x.height, x.group_by('split', 'src').agg(pl.len(), pl.col('label').mean().round(4)).sort('split', 'src').to_dicts())
