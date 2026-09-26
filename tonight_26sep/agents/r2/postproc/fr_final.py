"""Apply R1 removals + R4 additions to the new France selections exactly like heur/build_variant.py (one parent per vendor,
existing selections first; cap 11 per S1) and compare with the lead's current files (same base + R1 + R4)."""
import polars as pl
W = '/home/arush/amlc_ws'; P = f'{W}/agents/r2/postproc'; key = ['s1_id', 'cand_id']; N = 259452
RULES = ['R1_decoyword_shift', 'R4_unique_emptyaddr']
def apply(sel_path, ch_path):
    sel = pl.read_parquet(sel_path).select(key).unique(maintain_order=True)
    ch = pl.read_parquet(ch_path).filter(pl.col('rule').is_in(RULES))
    rm = ch.filter(pl.col('act') == 'remove').select(key); ad = ch.filter(pl.col('act') == 'add').select(key)
    new = pl.concat([sel.join(rm, on=key, how='anti'), ad]).unique(maintain_order=True)
    new = new.unique('cand_id', keep='first', maintain_order=True)
    new = new.with_columns(pl.int_range(pl.len()).over('s1_id').alias('_r')).filter(pl.col('_r') < 11).drop('_r')
    return new, rm.height, ad.height
f6 = pl.read_parquet(f'{W}/heur/sel_F6.parquet').select(key)
for nm, base_sel, base_ch in (('v3u', 'sel_v3_blend.parquet', 'v3blend_changes.parquet'), ('v3u_f6op', 'sel_v3_blend_f6op.parquet', 'v3blend_f6op_changes.parquet')):
    new, nrm, nad = apply(f'{P}/sel/fr_{nm}.parquet', f'{P}/out/{nm}_changes.parquet')
    old, orm, oad = apply(f'{W}/heur/{base_sel}', f'{W}/heur/out/{base_ch}')
    new.write_parquet(f'{P}/sel/fr_{nm}_R14.parquet')
    a = new.join(old, on=key, how='anti'); r = old.join(new, on=key, how='anti')
    print(f'{nm}_R14: {new.height:,} pairs ({new.height / N:.4f}/S1, empty {(N - new["s1_id"].n_unique()) / N:.4f}); R1 -{nrm}, R4 +{nad} | '
          f'lead file {base_sel[:-8]}+R14: {old.height:,} ({old.height / N:.4f}/S1, empty {(N - old["s1_id"].n_unique()) / N:.4f}) | '
          f'vs lead: +{a.height:,} / -{r.height:,}; F6 selects {a.join(f6, on=key).height:,} of added, {r.join(f6, on=key).height:,} of removed; '
          f'agreement with F6 new {new.join(f6, on=key).height / new.height:.4f} old {old.join(f6, on=key).height / old.height:.4f}')
