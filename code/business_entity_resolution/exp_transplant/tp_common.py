"""exp26/transplant shared helpers: a lossless tokeniser (every character of the raw string is kept in some token),
token keys identical in spirit to src.normalize (lower + accent fold, apostrophes dropped), case patterns, and the
address comma-part classifier of src.normalize.normalize_address exposed per RAW part (so a part can be re-rendered
in place): street / unit / numeric / other / city / district / state / null."""
import re, sys
sys.path.insert(0, '/data/amlc/code')
from src import normalize as N  # noqa: E402

TOK_RE = re.compile(r"(?:[A-Za-z]\.){2,}(?:[A-Za-z](?!\w))?\.?|[^\W_]+(?:['’][^\W_]+)*|\s+|.", re.S)
DOT_RE = re.compile(r"(?:[A-Za-z]\.){2,}(?:[A-Za-z])?\.?")
STOP = frozenset(["and", "of", "the", "de", "des", "du", "la", "le", "les", "et", "d", "l", "en", "a", "au", "aux", "y", "an", "for"])
PARTICLES = ("de", "du", "des", "la", "le", "les", "l", "d", "a", "au", "aux")


def tokenize(s):
    """-> list of [surface, type]; type W word, N has digit, D dotted acronym (S.A.R.L.), S space, P punctuation."""
    out = []
    for m in TOK_RE.finditer(s or ''):
        t = m.group()
        if t.isspace():
            typ = 'S'
        elif DOT_RE.fullmatch(t):
            typ = 'D'
        elif t[0].isalnum():
            typ = 'N' if any(c.isdigit() for c in t) else 'W'
        else:
            typ = 'P'
        out.append([t, typ])
    return out


def key(t, typ='W'):
    if typ == 'D':
        return ''.join(c for c in t.lower() if c.isalpha())
    return N._prep(t).replace("'", "").replace("’", "")


def case_of(s):
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 'x'
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return 'U'
    if letters[0].isupper():
        return 'T'
    if all(c.islower() for c in letters):
        return 'L'
    return 'T'


def apply_case(t, c):
    if not t:
        return t
    if c == 'U':
        return t.upper()
    if c == 'T':
        return t[0].upper() + t[1:]
    if c == 'L':
        return t.lower()
    return t


def addr_parts(raw, ck):
    """Split a raw address on , and ; (separators kept) and classify every part exactly like normalize_address.
    -> list of dicts {raw, sep, cls, canon}; canon = normalised part tokens joined (city / state / district canonical)."""
    pieces = re.split(r"([,;])", raw or '')
    parts = [{'raw': pieces[i], 'sep': pieces[i + 1] if i + 1 < len(pieces) else '', 'cls': 'null', 'canon': ''}
             for i in range(0, len(pieces), 2)]
    procs = []
    for p in parts:
        t = N._prep(p['raw']).strip()
        procs.append(N._process_part(t, ck) if t else None)
    live = [i for i, p in enumerate(procs) if p is not None and not p[3]]
    if not live:
        return parts
    state_idx = max((i for i in live if procs[i][1]), key=lambda i: (procs[i][8], i), default=-1)
    district_idx = max((i for i in live if procs[i][2]), default=-1)
    street_found = False
    for i in live:
        p = procs[i]
        if i == state_idx:
            c = 'state'
        elif i == district_idx:
            c = 'district'
        elif p[5] and street_found:
            c = 'numeric'
        elif p[4]:
            c = 'street'
            street_found = True
        elif p[6]:
            c = 'unit'
        else:
            c = 'other'
        parts[i]['cls'] = c
        parts[i]['canon'] = p[1] if c == 'state' else (p[2] if c == 'district' else ' '.join(p[0]))
    if not street_found:
        for i in live:
            if parts[i]['cls'] == 'other' and procs[i][7]:
                parts[i]['cls'] = 'street'
                break
    others = [i for i in live if parts[i]['cls'] == 'other']
    if others:
        cands = [i for i in others if not N._HAS_DIGIT_RE.search(parts[i]['canon'])] or others
        cands = [i for i in cands if not N._DISTRICT_LIKE_RE.search(parts[i]['canon'])] or cands
        parts[cands[-1]]['cls'] = 'city'
    return parts


def street_type_of(k, ck):
    """canonical street type of a token key for source country ck, or ''."""
    cfg = N._COUNTRY_CFG.get(ck, N._CFG_DEFAULT)
    if ck != 'france' and k == 'st':
        return 'street'
    if ck == 'us' and k == 'dr':
        return 'drive'
    e = cfg['abbr'].get(k, k)
    return e if e in N._STREET_TYPES else ''


def legal_of(k, ck):
    """(canonical, kind) of a legal token key for country ck, or None."""
    return N._LEGAL_BY_COUNTRY.get(ck, N._LEGAL_DEFAULT).get(k)


FULL_LEGAL = frozenset(['private', 'limited', 'incorporated', 'corporation', 'company', 'etablissements', 'etablissement', 'public'])


def legal_spans(toks, ck):
    """Legal-form spans of a tokenised name, with src.normalize's rules simplified: STRONG legal words anywhere,
    EDGE / SUFFIX words when next to a STRONG one or (EDGE) as the last word. -> list of (i_first, i_last, canon, surf)."""
    idx = [i for i, (t, ty) in enumerate(toks) if ty in 'WD']
    info = {i: legal_of(key(toks[i][0], toks[i][1]), ck) for i in idx}
    is_l = {i: info[i][0] for i in idx if info[i] and info[i][1] == 'strong'}
    for j, i in enumerate(idx):
        x = info[i]
        if not x or i in is_l:
            continue
        nb = ([idx[j - 1]] if j > 0 else []) + ([idx[j + 1]] if j + 1 < len(idx) else [])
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
    if cur:
        spans.append(cur)
    out = []
    for a, b, _, cs in spans:
        canon = tuple(sorted(set(cs), key=lambda c: N._LEGAL_RANK.get(c, 99)))
        out.append((a, b, canon, ''.join(t for t, _ in toks[a:b + 1])))
    return out


def legal_style(surf):
    s = surf.lower()
    if '.' in s:
        return 'dot'
    return 'full' if any(w in FULL_LEGAL for w in re.findall(r"[a-z]+", s)) else 'abbr'
