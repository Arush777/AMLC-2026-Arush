"""exp26/transplant step 1a: LABEL-FREE vocabulary / format statistics of one (country, split) from the raw S1 and
vendor records (sampled), per side (s1 / v): legal-form spans and their surface variants, street types (+ abbreviation
variants, position first/last), French particles after a leading street type, street-name words, locality / unit words,
cities / states / départements with their raw surfaces, the state / département / none rendering mix, city ->
département / région co-occurrence, domain TLDs, and the raw lower-case surface of every folded word key (accents).
No labels are read. Usage: tp_stats.py COUNTRY SPLIT   (-> /data/amlc/exp26/transplant/stats_COUNTRY_SPLIT.pkl)"""
import sys, pickle, time, collections, re
sys.path.insert(0, '/data/amlc/exp26/transplant/code')
import polars as pl
from tp_common import tokenize, key, addr_parts, street_type_of, legal_of, PARTICLES, N

R, O = '/data/amlc', '/data/amlc/exp26/transplant'
country, split = sys.argv[1], sys.argv[2]
NS1, NV = int(sys.argv[3]) if len(sys.argv) > 3 else 250_000, int(sys.argv[4]) if len(sys.argv) > 4 else 500_000
TABS = {'train': (['s1'], ['s2', 's3']), 'test': (['t1'], ['t2', 't3'])}[split]
T0 = time.time()
TLD_RE = re.compile(r"\.(c[o0]m|co\.in|in|fr|net|org|biz|info)\s*$")
FULL_LEGAL = {'private', 'limited', 'incorporated', 'corporation', 'company', 'etablissements', 'etablissement', 'public'}


def log(*a):
    print(f'[+{time.time() - T0:5.0f}s]', *a, flush=True)


def load(tabs, n):
    d = pl.concat([pl.scan_parquet(f'{R}/norm/{t}.parquet').filter(pl.col('country') == country)
                   .select('entity_id', 'raw_name', 'raw_address') for t in tabs]).collect()
    return d.sample(min(n, d.height), seed=7, shuffle=True), d.height


def legal_spans(toks, ck):
    """-> list of (i_first, i_last, canon tuple, surface lower) over token indices."""
    idx = [i for i, (t, ty) in enumerate(toks) if ty in 'WD']
    info = {}
    for j, i in enumerate(idx):
        k = key(toks[i][0], toks[i][1])
        info[i] = legal_of(k, ck)
    is_l = {}
    for j, i in enumerate(idx):
        x = info[i]
        if not x:
            continue
        if x[1] == 'strong':
            is_l[i] = x[0]
    for j, i in enumerate(idx):
        x = info[i]
        if not x or i in is_l:
            continue
        nb = [idx[j - 1]] if j > 0 else []
        nb += [idx[j + 1]] if j + 1 < len(idx) else []
        if any(n in is_l for n in nb) or (x[1] == 'edge' and j == len(idx) - 1 and j > 0):
            is_l[i] = x[0]
    spans, cur = [], None
    for j, i in enumerate(idx):
        if i in is_l:
            if cur and j == cur[2] + 1:
                cur[1] = i; cur[3].append(is_l[i]); cur[2] = j
            else:
                if cur:
                    spans.append(cur)
                cur = [i, i, j, [is_l[i]]]
        # non-legal word breaks the span
    if cur:
        spans.append(cur)
    out = []
    for a, b, _, cs in spans:
        canon = tuple(sorted(set(cs), key=lambda c: N._LEGAL_RANK.get(c, 99)))
        surf = ''.join(t for t, _ in toks[a:b + 1]).lower()
        out.append((a, b, canon, surf))
    return out


def style_of(surf):
    if '.' in surf:
        return 'dot'
    ws = re.findall(r"[a-z]+", surf)
    return 'full' if any(w in FULL_LEGAL for w in ws) else 'abbr'


st = {}
for side, tabs, n in (('s1', TABS[0], NS1), ('v', TABS[1], NV)):
    d, tot = load(tabs, n)
    log(country, split, side, 'records', tot, 'sampled', d.height)
    C = collections.defaultdict(collections.Counter)
    C['n']['records'] = d.height; C['n']['total'] = tot
    for name, addr in zip(d['raw_name'].to_list(), d['raw_address'].to_list()):
        toks = tokenize(name or '')
        for t, ty in toks:
            if ty == 'W':
                C['surf'][(key(t), t.lower())] += 1
        for a, b, canon, surf in legal_spans(toks, country):
            C['legal'][canon] += 1
            C['legal_surf'][(canon, style_of(surf), surf)] += 1
        m = TLD_RE.search((name or '').lower())
        if m:
            C['tld'][m.group(1)] += 1
        C['n']['name_all_upper'] += int(bool(name) and name.upper() == name and any(c.isalpha() for c in name))
        a = (addr or '').strip()
        if not a:
            C['n']['addr_empty'] += 1
            continue
        parts = addr_parts(a, country)
        cls = [p['cls'] for p in parts]
        C['form'][('state' in cls, 'district' in cls, 'city' in cls)] += 1
        city = next((p['canon'] for p in parts if p['cls'] == 'city'), '')
        for p in parts:
            c = p['cls']
            raw = p['raw'].strip()
            ptoks = tokenize(raw)
            for t, ty in ptoks:
                if ty == 'W':
                    C['surf'][(key(t), t.lower())] += 1
            if c == 'city':
                C['city'][p['canon']] += 1; C['city_surf'][(p['canon'], raw)] += 1
            elif c == 'state':
                C['state'][p['canon']] += 1; C['state_surf'][(p['canon'], raw)] += 1
                if city:
                    C['city_state'][(city, p['canon'])] += 1
            elif c == 'district':
                C['district'][p['canon']] += 1; C['district_surf'][(p['canon'], raw)] += 1
                if city:
                    C['city_district'][(city, p['canon'])] += 1
            elif c == 'street':
                w = [(i, t, key(t)) for i, (t, ty) in enumerate(ptoks) if ty == 'W']
                typ = [(j, i, t, k, street_type_of(k, country)) for j, (i, t, k) in enumerate(w)]
                typ = [x for x in typ if x[4]]
                if typ:
                    j, i, t, k, canon = typ[0] if (typ[0][0] == 0 and country == 'france') else typ[-1]
                    dot = '.' if i + 1 < len(ptoks) and ptoks[i + 1][0] == '.' else ''
                    C['types'][canon] += 1
                    C['type_surf'][(canon, t.lower() + dot)] += 1
                    pos = 'first' if j == 0 else ('last' if j == len(w) - 1 else 'mid')
                    C['type_pos'][(canon, pos)] += 1
                    rest = [x for x in w if x[0] != i]
                    if pos == 'first':
                        pk = []
                        for _, tt, kk in rest:
                            if kk in PARTICLES:
                                pk.append(tt.lower())
                            else:
                                break
                        C['particle'][' '.join(pk)] += 1
                    for _, tt, kk in rest:
                        if kk not in PARTICLES and not street_type_of(kk, country):
                            C['street_words'][kk] += 1
                else:
                    C['n']['street_no_type'] += 1
                    for i, t, k in w:
                        C['street_words'][k] += 1
            elif c in ('other', 'unit', 'numeric'):
                ws = [key(t) for t, ty in ptoks if ty == 'W']
                if c == 'unit' and ws:
                    C['unit_words'][ws[0]] += 1
                for k in ws:
                    C['addr_words'][k] += 1
    st[side] = {k: dict(v) for k, v in C.items()}
    log(side, 'done', {k: len(v) for k, v in st[side].items()})
pickle.dump(st, open(f'{O}/stats_{country}_{split}.pkl', 'wb'))
log('wrote', f'{O}/stats_{country}_{split}.pkl')
for side in ('s1', 'v'):
    s = st[side]
    top = lambda k, n=12: sorted(s.get(k, {}).items(), key=lambda x: -x[1])[:n]
    log(side, 'legal', top('legal')); log(side, 'types', top('types')); log(side, 'type_surf', top('type_surf', 25))
    log(side, 'particle', top('particle')); log(side, 'form', top('form')); log(side, 'state_surf', top('state_surf', 15))
    log(side, 'city', top('city', 20)); log(side, 'tld', top('tld')); log(side, 'unit_words', top('unit_words'))
    log(side, 'n', s['n'])
