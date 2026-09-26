"""exp26/transplant step 2: transplant labelled pairs (s1_id, cand_id, label, split[, ...]) from SRC vocabulary into
TGT vocabulary. Raw S1 / vendor texts are joined from /data/amlc/norm (train tables s1, s2+s3). Output keeps label,
split, source ids and adds text_a / text_b in the cross-encoder format 'name | address' (name only if no address),
the transplanted raw fields and the source texts.
Usage: tp_run.py IN.parquet OUT.parquet SRC SRC_SPLIT TGT TGT_SPLIT [WORKERS] [DEMO_N]"""
import sys, time, os
sys.path.insert(0, '/data/amlc/exp26/transplant/code')
import polars as pl
import multiprocessing as mp

R = '/data/amlc'
T0 = time.time()
_TP = None


def log(*a):
    print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)


def _init(src, ss, tgt, ts):
    global _TP
    from tp_core import Transplanter
    tr = pl.read_parquet(f'{R}/exp26/anatomy/token_ratio.parquet')
    _TP = Transplanter(src, ss, tgt, ts, tr, simplify_addr=os.environ.get('TP_SIMPLIFY_ADDR') == '1')


def _work(rows):
    out = []
    for sid, cid, n1, a1, n2, a2 in rows:
        try:
            x = _TP.pair(sid, cid, n1 or '', a1 or '', n2 or '', a2 or '')
            out.append((x[0], x[1], x[2], x[3], x[4]['typo'], x[4]['concat'], x[4]['legal'], x[4]['reorder'], ''))
        except Exception as e:  # keep going; reported
            out.append((None, None, None, None, 0, 0, 0, 0, f'{type(e).__name__}: {e}'))
    return out


def fmt(n, a):
    n, a = (n or '').strip(), (a or '').strip()
    return n + ' | ' + a if a else n


def raw_texts(df):
    s1 = pl.read_parquet(f'{R}/norm/s1.parquet', columns=['entity_id', 'raw_name', 'raw_address']).unique('entity_id', keep='first')
    v = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for t in ('s2', 's3')]).unique('entity_id', keep='first')
    df = df.join(s1.rename({'entity_id': 's1_id', 'raw_name': 'n1', 'raw_address': 'a1'}), on='s1_id', how='left')
    return df.join(v.rename({'entity_id': 'cand_id', 'raw_name': 'n2', 'raw_address': 'a2'}), on='cand_id', how='left')


if __name__ == '__main__':
    inp, outp, src, ss, tgt, ts = sys.argv[1:7]
    W = int(sys.argv[7]) if len(sys.argv) > 7 else 6
    demo = int(sys.argv[8]) if len(sys.argv) > 8 else 0
    df = pl.read_parquet(inp)
    if demo:
        df = df.sample(demo, seed=11)
    df = raw_texts(df)
    log('pairs', df.height, 'missing raw', df.select(pl.col('n1').is_null().sum(), pl.col('n2').is_null().sum()).row(0))
    rows = list(zip(df['s1_id'].to_list(), df['cand_id'].to_list(), df['n1'].to_list(), df['a1'].to_list(), df['n2'].to_list(), df['a2'].to_list()))
    CH = 2000
    chunks = [rows[i:i + CH] for i in range(0, len(rows), CH)]
    res = []
    if W <= 1:
        _init(src, ss, tgt, ts)
        for c in chunks:
            res.extend(_work(c))
    else:
        with mp.get_context('spawn').Pool(W, initializer=_init, initargs=(src, ss, tgt, ts)) as pool:
            for k, r in enumerate(pool.imap(_work, chunks)):
                res.extend(r)
                if k % 50 == 0:
                    log(f'chunk {k + 1}/{len(chunks)}')
    cols = ['tn1', 'ta1', 'tn2', 'ta2', 'n_typo', 'n_concat', 'n_legal', 'n_reorder', 'err']
    R_ = pl.DataFrame(res, schema=[(c, pl.Utf8) if c in ('tn1', 'ta1', 'tn2', 'ta2', 'err') else (c, pl.Int32) for c in cols], orient='row')
    df = pl.concat([df, R_], how='horizontal')
    nerr = df.filter(pl.col('err') != '').height
    log('errors', nerr, df.filter(pl.col('err') != '')['err'].head(5).to_list())
    df = df.filter(pl.col('err') == '').with_columns(
        pl.struct('tn1', 'ta1').map_elements(lambda r: fmt(r['tn1'], r['ta1']), return_dtype=pl.Utf8).alias('text_a'),
        pl.struct('tn2', 'ta2').map_elements(lambda r: fmt(r['tn2'], r['ta2']), return_dtype=pl.Utf8).alias('text_b'),
        pl.struct('n1', 'a1').map_elements(lambda r: fmt(r['n1'], r['a1']), return_dtype=pl.Utf8).alias('src_text_a'),
        pl.struct('n2', 'a2').map_elements(lambda r: fmt(r['n2'], r['a2']), return_dtype=pl.Utf8).alias('src_text_b'))
    df = df.drop([c for c in ('text_a_right',) if c in df.columns])
    df.write_parquet(outp)
    log('wrote', outp, df.height, 'typo-derived words', int(df['n_typo'].sum()), 'concat', int(df['n_concat'].sum()),
        'reordered street parts', int(df['n_reorder'].sum()))
    if demo:
        import textwrap
        for r in df.head(demo).iter_rows(named=True):
            print('-' * 110)
            print(f"label={r['label']}  S1  src: {r['src_text_a']}\n          S1  tgt: {r['text_a']}\n          V   src: {r['src_text_b']}\n          V   tgt: {r['text_b']}")
