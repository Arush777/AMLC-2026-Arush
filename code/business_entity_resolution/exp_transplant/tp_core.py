"""exp26/transplant core: move ONE real labelled (S1 record, vendor record) pair from a source country's vocabulary
into a target country's vocabulary. Nothing about the pair's operations or label is invented:
  * one consistent map per pair (same source word -> same target word on both sides; distinct source words -> distinct
    target words, never a target that is a 1-edit neighbour of another target of the pair);
  * word classes are label-free and rank-matched: category/template words (vendor/S1 ratio 0.7-1.3, frequent in S1
    names) by frequency rank, generator-injected words (ratio >= 2) by ratio rank, other name words by frequency
    quantile, legal forms by vendor frequency rank, street types by frequency rank (abbreviation kept as abbreviation,
    target's own variants), street-name words / locality words by frequency quantile, city -> target city within the
    target state mapped from the source state, state rendered in the target side's own mix (région / département /
    none for French vendors; name / code / script for Indian vendors);
  * a vendor word that is a typo / abbreviation / concatenation of an S1 word is re-derived from the S1 word's target
    with the same edit (substitution / deletion / insertion / transposition / look-alike digit / prefix / skeleton);
  * numbers, number edits, punctuation, decorations, word order and casing are kept; French street parts are
    re-ordered to 'NUM TYPE [particle] NAME'.
Jitter inside a rank band is seeded by (S1 id, source word), so an S1 entity is rendered identically in all its pairs."""
import pickle, hashlib, random, re
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein
from tp_common import (tokenize, key, case_of, apply_case, addr_parts, street_type_of, legal_of, legal_spans,
                       legal_style, STOP, PARTICLES, N)

O = '/data/amlc/exp26/transplant'
LEET = {'o': '0', 'l': '1', 'i': '1', 'e': '3', 'a': '4', 's': '5', 'g': '6', 't': '7', 'b': '8'}
ALPHA = 'abcdefghijklmnopqrstuvwxyz'
NUM_PREFIX = frozenset(['no', 'n', 'nos', 'number', 'num', 'hno'])
ACR = frozenset(['sarl', 'sas', 'sasu', 'eurl', 'sa', 'sci', 'snc', 'ei', 'scp', 'scop', 'gie', 'llc', 'llp', 'pllc', 'pc', 'lp', 'plc', 'opc'])


def h64(*a):
    return int.from_bytes(hashlib.blake2b('\x1f'.join(map(str, a)).encode(), digest_size=8).digest(), 'big')


def ranked(c, min_n=1):
    return [k for k, v in sorted(c.items(), key=lambda x: (-x[1], str(x[0]))) if v >= min_n]


def qmap(keys):
    n = max(1, len(keys))
    return {k: (i + 0.5) / n for i, k in enumerate(keys)}


def wpick(items, seed):
    """weighted choice from [(item, weight)] with a deterministic seed."""
    tot = sum(w for _, w in items)
    if tot <= 0:
        return items[0][0]
    r = (seed % 10**9) / 10**9 * tot
    for it, w in items:
        r -= w
        if r <= 0:
            return it
    return items[-1][0]


def merge(*cs):
    out = {}
    for c in cs:
        for k, v in (c or {}).items():
            out[k] = out.get(k, 0) + v
    return out


def is_subseq(a, b):
    it = iter(b)
    return all(c in it for c in a)


def transfer(k1, k2, t1, seed):
    """Re-apply the edit that turns source word k1 into k2 onto target word t1."""
    rng = random.Random(seed)
    if not t1:
        return t1
    if 3 <= len(k2) < len(k1) and k1.startswith(k2):  # prefix abbreviation 'Tech' < 'Technologies'
        n = min(len(t1) - 1, max(2, round(len(t1) * len(k2) / len(k1))))
        return t1[:n] if n >= 2 else t1
    if 2 <= len(k2) <= 0.65 * len(k1) and k2[0] == k1[0] and is_subseq(k2, k1):  # skeleton 'Mgmt' < 'Management'
        n = max(2, round(len(t1) * len(k2) / len(k1)))
        cons = [c for c in t1[1:] if c not in 'aeiouyéèàù']
        out = t1[0] + ''.join(cons[:n - 1])
        return out if out != t1 else t1[:n]
    ops = Levenshtein.editops(k1, k2).as_list()
    t = list(t1)
    L1, Lt = max(1, len(k1)), len(t1)
    pos_of = lambda sp: min(max(Lt - 1, 0), int(round(sp * Lt / L1)))
    # adjacent transposition = two replaces at sp, sp+1 with swapped letters
    if len(ops) == 2 and all(o[0] == 'replace' for o in ops) and ops[1][1] == ops[0][1] + 1 and \
            k2[ops[0][2]] == k1[ops[1][1]] and k2[ops[1][2]] == k1[ops[0][1]] and Lt >= 2:
        p = min(pos_of(ops[0][1]), Lt - 2)
        t[p], t[p + 1] = t[p + 1], t[p]
        out = ''.join(t)
        return out if out != t1 else t1[::-1][:Lt]
    if len(ops) == 2 and {o[0] for o in ops} == {'delete', 'insert'} and Lt >= 3:  # transposition as delete + insert
        de = next(o for o in ops if o[0] == 'delete'); ins = next(o for o in ops if o[0] == 'insert')
        if k1[de[1]] == k2[ins[2]] and abs(de[1] - ins[1]) <= 2:
            p = min(pos_of(min(de[1], ins[1])), Lt - 2)
            t[p], t[p + 1] = t[p + 1], t[p]
            out = ''.join(t)
            if out != t1:
                return out
    for tag, sp, dp in reversed(ops):
        p = pos_of(sp)
        if tag == 'replace':
            new, old = k2[dp], k1[sp]
            if new.isdigit() and LEET.get(old) == new:  # look-alike digit
                js = sorted((j for j, c in enumerate(t) if c in LEET), key=lambda j: abs(j - p))
                if js:
                    t[js[0]] = LEET[t[js[0]]]
                    continue
            if p < len(t):
                t[p] = rng.choice([c for c in ALPHA if c != t[p]])
        elif tag == 'delete':
            if len(t) > 2 and p < len(t):
                del t[p]
        elif tag == 'insert':
            ins = k2[dp]
            if dp > 0 and k2[dp - 1] == ins and p > 0:
                t.insert(p, t[p - 1])
            elif dp + 1 < len(k2) and k2[dp + 1] == ins and p < len(t):
                t.insert(p, t[p])
            else:
                t.insert(p, rng.choice(ALPHA))
    out = ''.join(t)
    if out == t1:
        p = rng.randrange(Lt)
        out = t1[:p] + rng.choice([c for c in ALPHA if c != t1[p]]) + t1[p + 1:]
    return out


def name_classes(tr, country, split):
    """label-free name-word classes of one (country, split) from token_ratio: CAT (ratio 0.7-1.3, >= 0.05% of S1
    names, by S1 frequency), INJ (ratio >= 2, >= 30 vendor occurrences, by ratio; typo variants / concatenations of
    frequent S1 words and scrambled legal words removed), OTH (the rest with >= 2 S1 occurrences, by S1 frequency)."""
    from rapidfuzz import process
    d = tr.filter((pl.col('country') == country) & (pl.col('split') == split) & pl.col('t').str.contains(r'^[a-z]{2,}$')
                  & ~pl.col('t').is_in(list(STOP)))
    d = d.filter(pl.Series([legal_of(k, country) is None for k in d['t'].to_list()]))
    iscat = pl.col('ratio_v_over_s1').is_between(0.7, 1.3) & (pl.col('per_s1') >= 5e-4)
    isinj = (pl.col('ratio_v_over_s1') >= 2) & (pl.col('n_v') >= 30) & (pl.col('per_v') >= 2e-5)
    cat = d.filter(iscat).sort(['n_s1', 't'], descending=[True, False])['t'].to_list()
    inj0 = d.filter(isinj & ~iscat).sort(['ratio_v_over_s1', 'n_v', 't'], descending=[True, True, False])['t'].to_list()
    allw = tr.filter((pl.col('country') == country) & (pl.col('split') == split) & pl.col('t').str.contains(r'^[a-z]{2,}$'))
    freq = allw.filter(pl.col('n_s1') >= 50).sort('n_s1', descending=True)['t'].to_list()[:8000]
    ns1 = dict(zip(d['t'].to_list(), d['n_s1'].to_list()))
    subs = [w for w in cat if len(w) >= 5] + [w for w in freq[:1500] if len(w) >= 5]
    inj = []
    for k in inj0:
        rare = ns1.get(k, 0) < 5
        if N._fuzzy_legal_word(k) or N._deleet(k) != k:
            continue
        if rare and len(k) >= 4 and process.extractOne(k, [w for w in freq if w != k], scorer=fuzz.ratio, score_cutoff=85) is not None \
                and min(Levenshtein.distance(k, w) for w in freq[:8000] if abs(len(w) - len(k)) <= 2) <= 2:
            continue  # typo variant of a frequent word ('intemational', 'eastem', 'servlces')
        if len(k) < 4 or (len(k) >= 10 and any((k.startswith(w) or k.endswith(w)) and len(k) >= len(w) + 3 for w in subs)):
            continue  # acronyms; domain-form concatenations ('colematernelle', 'centrehospitalier')
        inj.append(k)
    oth = d.filter(~iscat & ~pl.col('t').is_in(inj) & (pl.col('n_s1') >= 2)).sort(['n_s1', 'n_v', 't'], descending=[True, True, False])['t'].to_list()
    return cat, inj, oth, oth


class Transplanter:
    def __init__(self, src, src_split, tgt, tgt_split, tr, simplify_addr=False):
        self.simplify = simplify_addr  # drop locality / unit parts (target format street, city, state)
        S = pickle.load(open(f'{O}/stats_{src}_{src_split}.pkl', 'rb'))
        T = pickle.load(open(f'{O}/stats_{tgt}_{tgt_split}.pkl', 'rb'))
        self.src, self.tgt = src, tgt
        cs, is_, os_, _ = name_classes(tr, src, src_split)
        ct, it, _, ot = name_classes(tr, tgt, tgt_split)
        self.q = {'cat': qmap(cs), 'inj': qmap(is_), 'oth': qmap(os_)}
        ot = [k for k in ot if len(k) >= 3 and k not in ('bis', 'ter', 'quater', 'ste')]
        self.pool = {'cat': ct, 'inj': it, 'oth': ot}
        self.jit = {'cat': max(1, int(0.03 * len(ct))), 'inj': 1, 'oth': max(3, int(0.01 * len(ot)))}
        self.src_cat, self.src_inj = set(cs), set(is_)
        tcount = dict(zip(*tr.filter((pl.col('country') == tgt) & (pl.col('split') == tgt_split)).select('t', 'n_s1').to_dict(as_series=False).values()))
        self.tgt_known = {k for k, v in tcount.items() if v >= 20}
        self.scount = dict(zip(*tr.filter((pl.col('country') == src) & (pl.col('split') == src_split)).select('t', 'n_s1').to_dict(as_series=False).values()))
        # stop words: identity when the target uses the word, else by rank among the target's stop words
        tstop = ranked({k: tcount.get(k, 0) for k in STOP}, 50)
        self.stop = {}
        free = [k for k in tstop]
        scount = dict(zip(*tr.filter((pl.col('country') == src) & (pl.col('split') == src_split)).select('t', 'n_s1').to_dict(as_series=False).values()))
        for k in ranked({k: scount.get(k, 0) for k in STOP}, 1):
            if k in tstop:
                self.stop[k] = k
        rest_t = [k for k in free if k not in self.stop.values()]
        for i, k in enumerate(k for k in ranked({k: scount.get(k, 0) for k in STOP}, 1) if k not in self.stop):
            self.stop[k] = rest_t[i] if i < len(rest_t) else k
        # legal forms by vendor frequency rank
        sl, tl = ranked(S['v'].get('legal', {}), 20), ranked(T['v'].get('legal', {}), 20)
        self.q['legal'], self.pool['legal'] = qmap(sl), tl
        ls = merge(T['s1'].get('legal_surf', {}), T['v'].get('legal_surf', {}))
        self.legal_surf = {}
        for (canon, style, surf), n in ls.items():
            self.legal_surf.setdefault(canon, {}).setdefault(style, []).append((' '.join(surf.split()), n))
        # street types
        self.q['type'] = qmap(ranked(merge(S['s1'].get('types', {}), S['v'].get('types', {})), 50))
        self.pool['type'] = ranked(merge(T['s1'].get('types', {}), T['v'].get('types', {})), 50)
        self.type_full, self.type_abbr = {'s1': {}, 'v': {}}, {}
        for side in ('s1', 'v'):
            for (canon, surf), n in T[side].get('type_surf', {}).items():
                if key(surf.rstrip('.')) == canon:
                    self.type_full[side].setdefault(canon, []).append((surf, n))
                elif side == 'v' and n >= 20:
                    self.type_abbr.setdefault(canon, []).append((surf, n))
        tp = merge(T['s1'].get('type_pos', {}))
        first = sum(v for (c, p), v in tp.items() if p == 'first'); tot = sum(tp.values()) or 1
        self.reorder = first / tot > 0.5
        self.particles = [(p, n) for p, n in T['s1'].get('particle', {}).items() if n >= 50] if self.reorder else []
        # street-name, locality and unit words (target pools without types / legal / stop / unit / number words)
        def clean(keys, ck):
            return [k for k in keys if re.fullmatch('[a-z]{2,}', k) and k not in STOP and k not in PARTICLES
                    and k not in NUM_PREFIX and not street_type_of(k, ck) and legal_of(k, ck) is None
                    and k not in N._UNIT_WORDS and k not in ('null', 'na', 'none', 'bis', 'ter', 'quater', 'st', 'ste')]
        self.q['unit'] = qmap(ranked(merge(S['s1'].get('unit_words', {}), S['v'].get('unit_words', {})), 20))
        self.pool['unit'] = ranked(merge(T['s1'].get('unit_words', {}), T['v'].get('unit_words', {})), 20)
        self.src_unit = set(self.q['unit'])
        self.q['stw'] = qmap(clean(ranked(merge(S['s1'].get('street_words', {}), S['v'].get('street_words', {})), 2), src))
        self.pool['stw'] = clean(ranked(merge(T['s1'].get('street_words', {}), T['v'].get('street_words', {})), 3), tgt)
        self.q['adw'] = qmap(clean(ranked(merge(S['s1'].get('addr_words', {}), S['v'].get('addr_words', {})), 2), src))
        self.pool['adw'] = clean(ranked(merge(T['s1'].get('addr_words', {}), T['v'].get('addr_words', {})), 3), tgt)
        self.jit.update({'legal': 0, 'type': 0, 'unit': 0, 'stw': max(3, int(0.01 * len(self.pool['stw']))),
                         'adw': max(2, int(0.01 * len(self.pool['adw'])))})
        # cities / states
        tot_c = sum(T['s1'].get('city', {}).values()) or 1
        cities = {c: n for c, n in T['s1'].get('city', {}).items() if n >= max(3, 2e-4 * tot_c)}
        cst = {}
        for (c, s), n in merge(T['s1'].get('city_state', {}), T['v'].get('city_state', {})).items():
            if c in cities and n > cst.get(c, ('', 0))[1]:
                cst[c] = (s, n)
        self.state_cities = {}
        for c, n in cities.items():
            if c in cst:
                self.state_cities.setdefault(cst[c][0], []).append((c, n))
        self.states = [(s, sum(n for _, n in v)) for s, v in sorted(self.state_cities.items())]
        self.q['state'] = qmap(ranked(merge(S['s1'].get('state', {}))))
        cd = {}
        for (c, d), n in T['v'].get('city_district', {}).items():
            if n > cd.get(c, ('', 0))[1]:
                cd[c] = (d, n)
        self.city_district = {c: d for c, (d, _) in cd.items()}
        self.city_surf, self.state_surf, self.district_surf, self.form = {}, {}, {}, {}
        for side in ('s1', 'v'):
            cs_ = {}
            for (c, s), n in T[side].get('city_surf', {}).items():
                if n > cs_.get(c, ('', 0))[1]:
                    cs_[c] = (s, n)
            self.city_surf[side] = {c: s for c, (s, _) in cs_.items()}
            self.state_surf[side] = {}
            for (c, s), n in T[side].get('state_surf', {}).items():
                self.state_surf[side].setdefault(c, []).append((s, n))
            self.district_surf[side] = {}
            for (c, s), n in T[side].get('district_surf', {}).items():
                self.district_surf[side].setdefault(c, []).append((s, n))
            f = T[side].get('form', {})
            ps = sum(v for (hs, hd, hc), v in f.items() if hs); pd = sum(v for (hs, hd, hc), v in f.items() if hd and not hs)
            tot = sum(f.values()) or 1
            self.form[side] = [('state', ps / tot), ('district', pd / tot), ('none', max(0.0, 1 - (ps + pd) / tot))]
        # TLDs and surfaces (accents / apostrophes) of target keys
        self.q['tld'] = qmap(ranked(merge(S['v'].get('tld', {})), 20)); self.pool['tld'] = ranked(merge(T['v'].get('tld', {})), 20) or ['com']
        self.surf = {}
        for side in ('s1', 'v'):
            best = {}
            for (k, s), n in T[side].get('surf', {}).items():
                if n > best.get(k, ('', 0))[1]:
                    best[k] = (s, n)
            self.surf[side] = {k: s for k, (s, _) in best.items() if s != k}

    # ------------------------------------------------------------------ helpers
    def _choose(self, cls, k, sid, used, M, qdefault=None):
        pool = self.pool[cls]
        if not pool:
            return k
        q = self.q[cls].get(k)
        if q is None:
            q = qdefault if qdefault is not None else 0.7 + 0.3 * (h64('tail', k) % 10**6) / 10**6
        n = len(pool); base = min(n - 1, int(q * n)); j = self.jit.get(cls, 0)
        off = (h64(sid, cls, k) % (2 * j + 1)) - j if j else 0
        start = min(n - 1, max(0, base + off))
        for d in range(0, 4 * n):
            i = start + ((d + 1) // 2) * (1 if d % 2 else -1) if d else start
            if not 0 <= i < n:
                continue
            t = pool[i]
            if t in used and used[t] != k:
                continue
            if len(t) >= 4 and any(len(u) >= 4 and Levenshtein.distance(t, u) <= 1 and used[u] != k for u in used):
                continue
            return t
        return pool[start]

    def _surface(self, t, side, like):
        s = self.surf[side].get(t, t)
        return apply_case(s, case_of(like)) if ' ' not in s else ' '.join(apply_case(w, case_of(like)) for w in s.split(' '))

    def _word_class(self, k, where):
        if where != 'name' and k in self.src_unit:
            return 'unit'
        if where == 'name':
            if k in self.src_cat:
                return 'cat'
            if k in self.src_inj:
                return 'inj'
            return 'oth'
        return 'stw' if where == 'street' else 'adw'

    def _find_base(self, k2, cands):
        best, bs = None, 0
        for k1 in cands:
            if k1 == k2:
                continue
            if 3 <= len(k2) < len(k1) and k1.startswith(k2) and k2 not in self.src_cat and k2 not in self.src_inj:
                return k1
            if 2 <= len(k2) <= 0.65 * len(k1) and k2[0] == k1[0] and is_subseq(k2, k1) and k2 not in self.src_cat \
                    and k2 not in self.src_inj and len(k1) >= 6:
                return k1
            if min(len(k1), len(k2)) < 3:
                continue
            s = fuzz.ratio(k1, k2)
            if (s >= 80 or (Levenshtein.distance(k1, k2) <= 1 and min(len(k1), len(k2)) >= 4)) and s > bs:
                best, bs = k1, s
        return best

    # ------------------------------------------------------------------ main
    def pair(self, sid, cid, n1, a1, n2, a2):
        M, used, info = {}, {}, {'typo': 0, 'concat': 0, 'legal': 0, 'reorder': 0}
        side_tok = {1: tokenize(n1 or ''), 2: tokenize(n2 or '')}
        side_parts = {1: addr_parts(a1, self.src) if (a1 or '').strip() else [],
                      2: addr_parts(a2, self.src) if (a2 or '').strip() else []}
        # leet words ('C0imbatore') are words
        for s in (1, 2):
            for tk in side_tok[s]:
                if tk[1] == 'N':
                    k = key(tk[0])
                    dk = N._deleet(k)
                    if dk != k and dk.isalpha():
                        tk[1] = 'W'
        # ---- states and cities (target city drawn inside the target state mapped from the source state)
        SM, CM = {}, {}
        st_of = {s: next((p['canon'] for p in side_parts[s] if p['cls'] == 'state'), '') for s in (1, 2)}
        for s in (1, 2):
            sc = st_of[s] or st_of[1] or st_of[2]
            if sc and sc not in SM:
                taken = set(SM.values())
                opts = [(x, n) for x, n in self.states if x not in taken] or self.states
                SM[sc] = wpick(opts, h64(sid, 'state', sc)) if opts else ''
        for s in (1, 2):
            sc = st_of[s] or st_of[1] or st_of[2]
            for p in side_parts[s]:
                if p['cls'] != 'city' or p['canon'] in CM:
                    continue
                c = p['canon']
                base = next((b for b in CM if fuzz.ratio(b, c) >= 85), None)
                if base:
                    CM[c] = ('typo', base)
                    continue
                tstate = SM.get(sc, '') if sc else ''
                opts = self.state_cities.get(tstate) or [x for v in self.state_cities.values() for x in v]
                taken = {v for v in CM.values() if isinstance(v, str)}
                opts2 = [(x, n) for x, n in opts if x not in taken] or [(x, n) for v in self.state_cities.values() for x, n in v if x not in taken] or opts
                CM[c] = wpick(opts2, h64(sid, 'city', c))
        def tcity(c):
            v = CM.get(c)
            return CM.get(v[1]) if isinstance(v, tuple) else v
        # city words also used inside names map to the target city (single-token source cities)
        for c, v in CM.items():
            tc = tcity(c)
            if tc and ' ' not in c and c not in M:
                M[c] = tc; used[tc] = c
        # ---- legal spans
        spans = {s: legal_spans(side_tok[s], self.src) for s in (1, 2)}
        LM = {}
        for s in (1, 2):
            for a, b, canon, surf in spans[s]:
                if canon not in LM:
                    taken = set(LM.values())
                    pool = self.pool['legal']
                    q = self.q['legal'].get(canon, 0.9)
                    i0 = min(len(pool) - 1, int(q * len(pool))) if pool else 0
                    cand = [pool[(i0 + d) % len(pool)] for d in range(len(pool))] if pool else [canon]
                    LM[canon] = next((c for c in cand if c not in taken), cand[0])
                    info['legal'] += 1
        # ---- name words: S1 side first, then vendor (typo / concat derivation against S1-only words)
        k1_all = [key(t, ty) for t, ty in side_tok[1] if ty == 'W']
        k2_all = [key(t, ty) for t, ty in side_tok[2] if ty == 'W']
        lidx = {s: {i for a, b, _, _ in spans[s] for i in range(a, b + 1)} for s in (1, 2)}
        name_upper = {s: (lambda x: x.upper() == x and any(c.isalpha() for c in x))((n1 if s == 1 else n2) or '') for s in (1, 2)}
        for s in (1, 2):
            s1_only = [k for k in dict.fromkeys(k1_all) if k not in set(k2_all)]
            for i, (t, ty) in enumerate(side_tok[s]):
                if ty != 'W' or i in lidx[s]:
                    continue
                k = key(t)
                if k in M or not k:
                    continue
                if k in STOP:
                    M[k] = self.stop.get(k, k); continue
                if len(k) <= 1 or (len(k) <= 3 and ((t.isupper() and not name_upper[s]) or self.scount.get(k, 0) < 50)):
                    M[k] = k; used.setdefault(k, k); continue   # initials / acronyms stay
                if s == 2 and i > 0 and side_tok[2][i - 1][0] == '.' and k in ('com', 'c0m', 'in', 'net', 'org', 'fr', 'biz', 'info'):
                    M[k] = self.pool['tld'][min(len(self.pool['tld']) - 1, int(self.q['tld'].get(k, 0.5) * len(self.pool['tld'])))]; continue
                if s == 2:
                    base = self._find_base(k, s1_only)
                    if base and base in M:
                        M[k] = transfer(base, k, M[base], h64(sid, 'typo', k)); used.setdefault(M[k], k); info['typo'] += 1; continue
                    if len(k) >= 5:
                        seq = [x for x in k1_all if x]
                        hit = None
                        for a in range(len(seq)):
                            acc = ''
                            for b in range(a, min(a + 5, len(seq))):
                                acc += seq[b]
                                if acc == k and b > a:
                                    hit = (a, b); break
                                if len(acc) >= len(k):
                                    break
                            if hit:
                                break
                        if hit and all(seq[x] in M for x in range(hit[0], hit[1] + 1)):
                            M[k] = ''.join(N._prep(M[seq[x]]).replace(' ', '').replace("'", '') for x in range(hit[0], hit[1] + 1))
                            info['concat'] += 1; continue
                cls = self._word_class(k, 'name')
                M[k] = self._choose(cls, k, sid, used, M); used[M[k]] = k
        # ---- address words
        TM = {}
        a1_keys = [key(t) for p in side_parts[1] if p['cls'] in ('street', 'other', 'unit', 'numeric') for t, ty in tokenize(p['raw']) if ty == 'W']
        a2_keys = set(key(t) for p in side_parts[2] if p['cls'] in ('street', 'other', 'unit', 'numeric') for t, ty in tokenize(p['raw']) if ty == 'W')
        a1_only = [k for k in dict.fromkeys(a1_keys) if k not in a2_keys]
        for s in (1, 2):
            for p in side_parts[s]:
                if p['cls'] not in ('street', 'other', 'unit', 'numeric'):
                    continue
                toks = tokenize(p['raw'])
                has_type = any(ty == 'W' and street_type_of(key(t), self.src) for t, ty in toks)
                where = 'street' if (p['cls'] == 'street' or has_type) else 'addr'
                for t, ty in toks:
                    if ty != 'W':
                        continue
                    k = key(t)
                    stp = street_type_of(k, self.src)
                    if stp:
                        if stp not in TM:
                            taken = set(TM.values()); pool = self.pool['type']
                            q = self.q['type'].get(stp, 0.95)
                            i0 = min(len(pool) - 1, int(q * len(pool))) if pool else 0
                            cand = [pool[(i0 + d) % len(pool)] for d in range(len(pool))] if pool else [stp]
                            TM[stp] = next((c for c in cand if c not in taken), cand[0])
                        continue
                    if k in M or not k:
                        continue
                    if k in STOP or k in PARTICLES:
                        M[k] = self.stop.get(k, k); continue
                    if len(k) <= 1 or k in NUM_PREFIX:
                        M[k] = k; continue
                    if s == 2:
                        base = self._find_base(k, a1_only)
                        if base and base in M:
                            M[k] = transfer(base, k, M[base], h64(sid, 'typo', k)); info['typo'] += 1; continue
                    cls = self._word_class(k, where)
                    M[k] = self._choose(cls, k, sid, used, M); used[M[k]] = k
        # ---- render
        out = {}
        for s in (1, 2):
            side = 's1' if s == 1 else 'v'
            out[f'n{s}'] = self._render_name(side_tok[s], spans[s], LM, M, side, sid, name_upper[s])
            out[f'a{s}'] = self._render_addr(side_parts[s], M, TM, SM, CM, tcity, side, sid, cid if s == 2 else sid, st_of, s, info)
        return out['n1'], out['a1'], out['n2'], out['a2'], info

    def _render_name(self, toks, spans, LM, M, side, sid, name_upper=False):
        starts = {a: (b, canon, surf) for a, b, canon, surf in spans}
        res, i = [], 0
        while i < len(toks):
            t, ty = toks[i]
            if i in starts:
                b, canon, surf = starts[i]
                tc = LM.get(canon, canon)
                style = legal_style(surf)
                vs = self.legal_surf.get(tc, {})
                opts = vs.get(style) or vs.get('abbr') or [x for v in vs.values() for x in v] or [(' '.join(tc), 1)]
                out = wpick(sorted(opts, key=lambda x: -x[1]), h64(sid, 'legal', tc, style))
                c = case_of(surf)
                src_acr = key(surf, 'D') in ACR or all(key(w) in ACR for w in surf.replace('.', ' ').split())
                nat = 'U' if (all(w in ACR for w in re.findall(r"[a-z]+", out.replace('.', ''))) or '.' in out) else 'T'
                if name_upper:
                    cc = 'U'
                elif c == 'L':
                    cc = 'L'
                elif c == 'U':
                    cc = nat if src_acr else 'U'
                else:
                    cc = 'T' if src_acr else nat
                if cc == 'U':
                    out = out.upper()
                elif cc == 'T':
                    out = ' '.join(w[:1].upper() + w[1:] for w in out.split(' '))
                res.append(out)
                i = b + 1
                continue
            if ty == 'W':
                k = key(t)
                tk = M.get(k, k)
                res.append(self._surface(tk, side, t) if tk != k else t)
            else:
                res.append(t)
            i += 1
        return ''.join(res)

    def _type_surface(self, stp_t, abbr, side, sid, like):
        if abbr and self.type_abbr.get(stp_t):
            s = wpick(sorted(self.type_abbr[stp_t], key=lambda x: -x[1]), h64(sid, 'tabbr', stp_t))
        else:
            opts = self.type_full[side].get(stp_t) or self.type_full['s1'].get(stp_t) or [(stp_t, 1)]
            s = wpick(sorted(opts, key=lambda x: -x[1]), h64(sid, 'tfull', stp_t, side))
        return apply_case(s, case_of(like))

    def _render_street(self, raw, M, TM, side, sid, info, part_cls):
        toks = tokenize(raw)
        widx = [i for i, (t, ty) in enumerate(toks) if ty == 'W']
        tix = [i for i in widx if street_type_of(key(toks[i][0]), self.src)]
        if not tix and self.src == 'us' and len(widx) >= 2 and key(toks[widx[-1]][0]) == 'saint' and toks[0][1] == 'N':
            tix = [widx[-1]]
        consumed = set()
        rend = {}
        for i in tix:
            t = toks[i][0]; k = key(t); stp = street_type_of(k, self.src) or 'street'
            abbr = k != stp
            rend[i] = self._type_surface(TM.get(stp, stp), abbr, side, sid, t)
            if i + 1 < len(toks) and toks[i + 1][0] == '.':
                consumed.add(i + 1)
        for i in widx:
            if i not in rend:
                k = key(toks[i][0]); tk = M.get(k, k)
                rend[i] = self._surface(tk, side, toks[i][0]) if tk != k else toks[i][0]
        # re-order 'NUM NAME... TYPE' -> 'NUM TYPE [particle] NAME...' for type-first targets
        if self.reorder and tix and part_cls in ('street', 'other'):
            ti = tix[-1]
            first_name = next((i for i in widx if i < ti and key(toks[i][0]) not in NUM_PREFIX and len(toks[i][0]) > 1), None)
            if first_name is not None and first_name < ti and all(toks[j][1] != 'W' for j in range(ti + 1, len(toks))):
                head = ''.join(toks[j][0] if j not in rend else rend[j] for j in range(0, first_name))
                mid_keys = [key(toks[j][0]) for j in range(first_name, ti) if toks[j][1] == 'W']
                mid = ''.join(rend.get(j, toks[j][0]) for j in range(first_name, ti) if j not in consumed).strip()
                tail = ''.join(rend.get(j, toks[j][0]) for j in range(ti + 1, len(toks)) if j not in consumed)
                part = wpick(sorted(self.particles, key=lambda x: -x[1]), h64(sid, 'particle', rend[ti].lower().rstrip('.'))) if self.particles else ''
                if part in ('d', 'de l') and mid and N._prep(mid[0]) not in 'aeiouyh':
                    part = 'de'
                if part and mid:
                    glue = {'d': "d'", 'de l': "de l'"}.get(part, part + ' ')
                    mid = (glue.upper() if case_of(mid) == 'U' else glue) + mid
                info['reorder'] += 1
                return (head + rend[ti] + ' ' + mid + tail).rstrip() if mid else (head + rend[ti] + tail)
        return ''.join(rend.get(j, toks[j][0]) for j in range(len(toks)) if j not in consumed)

    def _render_addr(self, parts, M, TM, SM, CM, tcity, side, sid, rid, st_of, s, info):
        if not parts:
            return ''
        if self.simplify:
            has_street = any(p['cls'] == 'street' for p in parts)
            keep, first_other = [], True
            for p in parts:
                if p['cls'] in ('other', 'unit'):
                    if has_street or not first_other:
                        continue
                    first_other = False
                keep.append(p)
            parts = keep
        rec_city = next((tcity(p['canon']) for p in parts if p['cls'] == 'city'), None)
        rec_state = SM.get(st_of[s] or st_of[1] or st_of[2], '')
        texts = []
        for p in parts:
            raw, c = p['raw'], p['cls']
            lead = raw[:len(raw) - len(raw.lstrip())]; body = raw.strip()
            up = case_of(body) == 'U'
            if c == 'null' or not body:
                texts.append((raw, p['sep'])); continue
            if c == 'city':
                v = CM.get(p['canon'])
                tc = tcity(p['canon'])
                surf = self.city_surf[side].get(tc) or self.city_surf['s1'].get(tc) or (tc or body).title()
                if isinstance(v, tuple):
                    surf = transfer(v[1], p['canon'], surf, h64(sid, 'ctypo', p['canon']))
                texts.append((lead + (surf.upper() if up else surf), p['sep'])); continue
            if c in ('state', 'district'):
                form = wpick(self.form[side], h64(sid, rid, 'form', side))
                if form == 'district' and rec_city and self.city_district.get(rec_city):
                    d = self.city_district[rec_city]
                    opts = self.district_surf[side].get(d) or self.district_surf['v'].get(d) or [(d.title(), 1)]
                    surf = wpick(opts, h64(sid, rid, 'dsurf'))
                elif form == 'none':
                    texts.append((None, p['sep'])); continue
                else:
                    opts = self.state_surf[side].get(rec_state) or self.state_surf['s1'].get(rec_state) or [((rec_state or body).title(), 1)]
                    surf = wpick(sorted(opts, key=lambda x: -x[1]), h64(sid, rid, 'ssurf'))
                texts.append((lead + (surf.upper() if up and len(body) > 3 else surf), p['sep'])); continue
            texts.append((lead + self._render_street(body, M, TM, side, sid, info, c), p['sep']))
        kept = [(t, sp) for t, sp in texts if t is not None]
        if not kept:
            return ''
        res = ''.join(t + (sp if j < len(kept) - 1 else '') for j, (t, sp) in enumerate(kept))
        if texts[-1][0] is not None and texts[-1][1]:
            res += texts[-1][1]
        return res.strip() if res.strip() else ''
