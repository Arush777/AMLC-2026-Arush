"""Generate the submission-#1 architecture page (static inline SVG). Usage: gen_arch.py OUT.html TEMPLATE.html"""
import html, sys
E = html.escape
W = 1545
svg, B = [], {}
KIND = {'f6': ('var(--f6f)', 'var(--f6s)'), 'ours': ('var(--of)', 'var(--os)'), 'rule': ('var(--rf)', 'var(--rs)'),
        'rm': ('var(--xf)', 'var(--xs)'), 'io': ('var(--iof)', 'var(--ios)'), 'out': ('var(--outf)', 'var(--outf)')}

def wrap(t, w, fs, k):
    n = max(8, int(w / (fs * k))); out, cur = [], ''
    for wd in t.split(' '):
        if cur and len(cur) + 1 + len(wd) > n: out.append(cur); cur = wd
        else: cur = f'{cur} {wd}' if cur else wd
    return out + ([cur] if cur else [])

def box(i, x, y, w, kind, title, mono=None, desc=None, badge=None, num=None, pad=10, extra=0):
    fill, stroke = KIND[kind]; tx = x + pad + (22 if num else 0); iw = w - 2 * pad - (22 if num else 0)
    items, cy = [], y + pad
    for ln in wrap(title, iw, 13.5, 0.55): cy += 15.5; items.append(('t', ln, cy))
    for m in ([mono] if isinstance(mono, str) else (mono or [])):
        for ln in wrap(m, iw, 10.5, 0.61): cy += 14; items.append(('m', ln, cy))
    if desc:
        cy += 2
        for ln in wrap(desc, iw, 10.5, 0.5): cy += 13.5; items.append(('d', ln, cy))
    h = cy - y + pad + extra
    tc = 'var(--outk)' if kind == 'out' else None
    s = [f'<rect x="{x}" y="{y}" width="{w}" height="{h:.1f}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>']
    if num: s.append(f'<circle cx="{x + pad + 8}" cy="{y + pad + 11}" r="9" fill="{stroke}"/><text x="{x + pad + 8}" y="{y + pad + 15}" class="n" text-anchor="middle">{num}</text>')
    for c, ln, yy in items:
        col = f' fill="{tc}"' if tc else (f' fill="{stroke}"' if c == 'm' else '')
        s.append(f'<text x="{tx}" y="{yy:.1f}" class="{c}"{col}>{E(ln)}</text>')
    if badge:  # evidence tag straddling the top border, right-aligned
        bw = len(badge) * 5.2 + 14; bx = x + w - bw - 10
        s.append(f'<rect x="{bx:.0f}" y="{y - 8}" width="{bw:.0f}" height="16" rx="8" fill="var(--paper)" stroke="{stroke}" stroke-width="1"/>'
                 f'<text x="{bx + 7:.0f}" y="{y + 3.5}" class="bdg" fill="{stroke}">{E(badge)}</text>')
    svg.append('\n'.join(s)); B[i] = (x, y, w, h); return y + h

def stack(specs, x, y, w, gap, chain=None):
    ids = []
    for sp in specs:
        sp = dict(sp); i = sp.pop('i'); k = sp.pop('k'); t = sp.pop('t'); y = box(i, x, y, w, k, t, **sp) + gap; ids.append(i)
    if chain:
        for a, b in zip(ids, ids[1:]): arrow([(B[a][0] + 34, B[a][1] + B[a][3]), (B[b][0] + 34, B[b][1])], stroke=chain)
    return y - gap

def container(x, y, w, h, kind, label, sub=None, zone='var(--oz)'):
    stroke = KIND[kind][1]
    svg.insert(0, f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{zone}" stroke="{stroke}" stroke-width="1.2" stroke-dasharray="5 4"/>'
                  f'<text x="{x + 12}" y="{y + 19}" class="cl" fill="{stroke}">{E(label)}</text>'
                  + (''.join(f'<text x="{x + 12}" y="{y + 34 + 13 * j}" class="d">{E(l)}</text>' for j, l in enumerate(wrap(sub, w - 24, 10.5, 0.5))) if sub else ''))

rm_ = lambda i: (B[i][0] + B[i][2], B[i][1] + B[i][3] / 2)
lm = lambda i: (B[i][0], B[i][1] + B[i][3] / 2)
tm = lambda i: (B[i][0] + B[i][2] / 2, B[i][1])
bm = lambda i: (B[i][0] + B[i][2] / 2, B[i][1] + B[i][3])

def arrow(pts, dash=False, stroke='var(--line)', w=1.5):
    d = 'M' + ' L'.join(f'{x:.1f} {y:.1f}' for x, y in pts)
    mk = {'var(--line)': 'ah', 'var(--os)': 'aho', 'var(--rs)': 'ahr'}[stroke]
    da = ' stroke-dasharray="5 4"' if dash else ''
    svg.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{w}"{da} marker-end="url(#{mk})"/>')

def hvh(a, b, xm): return [a, (xm, a[1]), (xm, b[1]), b]

# ---------------- column headers + lanes ----------------
XA, XB, XC, XD, XE, XF = 50, 225, 428, 700, 900, 1262
for x, w, t in [(XA, 150, 'INPUT'), (XB, 180, 'RETRIEVE'), (XC, 250, 'RERANK'), (XD, 180, 'MATCH + DECIDE'), (XE, 335, 'ADDED TONIGHT'), (XF, 265, 'OUTPUT')]:
    svg.append(f'<text x="{x}" y="30" class="ch">{t}</text><line x1="{x}" y1="38" x2="{x + w}" y2="38" stroke="var(--rule-line)" stroke-width="1"/>')

# ---------------- US / India lane ----------------
box('io_us', XA, 205, 150, 'io', 'US + India test set', '1,473,092 S1', 'companies, plus their S2/S3 vendor records. Each vendor belongs to at most one S1.')
box('ret_us', XB, 190, 180, 'f6', 'e5-small retriever', ['top-20 per vendor', '99.5% recall'],
    'Fine-tuned multilingual-e5-small embeds "name | address"; exact GPU nearest-neighbour search over same-country S1s.')
y_rr = stack([dict(i='rr1', k='f6', t='bge-reranker-v2-m3 · 568M', desc='Full name + address. Outputs p(this S1), p(another S1) and p(no match).'),
              dict(i='rr2', k='f6', t='e5-base name specialist', desc='Name-only evidence: renames, abbreviations, legal forms.'),
              dict(i='rr3', k='f6', t='e5-base address specialist', desc='Address-only evidence: street, house number, city.'),
              dict(i='rr4', k='f6', t='e5-small cross-encoder (v1)', desc='Earlier reranker, kept as one more opinion.'),
              dict(i='rr5', k='f6', t='String + number features', desc='Token ratios, core-name ratio, BM25, house-number match, name popularity (~50).')],
             XC + 10, 118, 230, 7)
container(XC, 50, 250, y_rr - 50 + 10, 'f6', 'F6 · LISTWISE CROSS-ENCODERS', 'Each scores vendor + candidate together, over the whole list plus a "no match" option.', zone='var(--f6z)')
box('lgb_us', XD, 150, 180, 'f6', 'LightGBM matcher', '255 leaves → p(match)', 'Fuses every reranker score and feature into one probability per vendor–S1 pair.')
box('rule_us', XD, 292, 180, 'f6', 'Vendor decision rule', ['p ≥ 0.50 and', 'p − p₂ ≥ 0.30'], 'Each vendor joins its best S1 only when confident and unambiguous. Caps 5 S2 / 6 S3 per S1.')
y_z = stack([dict(i='z1', k='ours', t='Uncertainty zone', num=1, mono='598,486 vendor records', desc="bge's no-match probability between 0.001 and 0.999, or a small top-2 margin. All other vendors keep F6's decision."),
             dict(i='z2', k='ours', t='Qwen3.5-4B + LoRA judge', num=2, mono='1,072,328 pairs scored', desc='LLM fine-tuned by us. Reads both records as text and answers "same company?" for the top-3 candidates of each zone vendor.'),
             dict(i='z3', k='ours', t='Combiner A · LightGBM', num=3, mono='18 features · 2 cross-fitted halves', badge='hold-out F0.5 0.99029 → 0.99176', desc="F6's p, rank, margin + Qwen logit, rank, margin + bge/e5 scores and no-match probabilities. Trained on F6's labelled hold-out."),
             dict(i='z4', k='ours', t='U1 set-context prior × 0.5', num=4, badge='hold-out +0.00010 / +0.00016', desc="Label-free. Nudges a pair by how its S1's confident matches split between S2 and S3, against the generator's split."),
             dict(i='z5', k='ours', t='Zone decision', num=5, mono='p ≥ 0.65 and margin ≥ 0.40', desc='Same caps: 5 S2 / 6 S3 per S1.')],
            XE + 12, 78, 311, 14, chain='var(--os)')
container(XE, 50, 335, y_z - 50 + 10, 'ours', 'RE-DECIDE ONLY WHERE F6 IS UNSURE')
y_sep = y_z + 10 + 16
svg.append(f'<line x1="40" y1="{y_sep}" x2="{XE + 335}" y2="{y_sep}" stroke="var(--rule-line)" stroke-width="1" stroke-dasharray="2 4"/>')

# ---------------- France lane ----------------
F0 = y_sep + 22
box('io_fr', XA, F0 + 75, 150, 'io', 'France test set', '259,452 S1', 'companies. Unseen country: no French labels anywhere in train.')
box('can_fr', XB, F0 + 50, 180, 'f6', 'Canonicalise, then retrieve', 'same e5-small retriever', 'Fixes France\'s documented noise: région ↔ département swaps, R./BD/PL/AV abbreviations, "(FRANCE)", "Ets".')
box('core_fr', XC + 10, F0 + 60, 230, 'f6', 'Core-name bge reranker', None, 'Strips legal forms (SARL, EURL, SASU), country and filler words that never occur in training, then scores name + address.')
box('match_fr', XD, F0 + 58, 180, 'f6', 'France matcher', ['LightGBM', 'accept p ≥ 0.60'], "F6's France picks: 855,255 pairs.")
y_r = stack([dict(i='r1', k='rm', t='R1 · drop shifted decoys', mono='−21 pairs', badge='0% true in US/IN labels', desc='Vendor adds a decoy-only word (holding, international, participations, distribution, snc) at house number +1…21 on the same street.'),
             dict(i='r4', k='rule', t='R4 · unique name, no address', mono='+1,168 pairs', badge='India rehearsal: 90.8% true', desc='Vendor has no address and its core name matches exactly one France S1.'),
             dict(i='ka', k='rule', t='Key A · invented brand, unique address', mono='+2,130 pairs', badge='India rehearsal: 98.6% true', desc='One-word made-up name at an exact address held by a single S1.'),
             dict(i='fill', k='rule', t='FILL · noise-word copies', mono='+8,627 pairs', badge='labelled pattern: 96–98.5% true', desc='Same address; only noise words added (fils, cie, associés, et, &, services). Our model accepts, F6 rejected.'),
             dict(i='dev', k='rule', t='DEV · "développement" copies', mono='+4,360 pairs', desc='Same address with "développement" added in the copy pattern.'),
             dict(i='cap', k='rule', t='One parent per vendor + caps', desc='≤ 5 S2 / 6 S3 / 11 matches per S1.')],
            XE + 12, F0 + 34, 311, 16, chain='var(--rs)')
container(XE, F0, 335, y_r - F0 + 10, 'rule', 'LABEL-FREE FRANCE RULES', zone='var(--rz)')
yo = max(B['core_fr'][1] + B['core_fr'][3], B['match_fr'][1] + B['match_fr'][3], B['can_fr'][1] + B['can_fr'][3]) + 60
box('ours_fr', XC + 10, max(yo, B['fill'][1] - 10), 450, 'ours', 'Our France model v2 · source of FILL only', 'e5 top-50 → features → LightGBM → isotonic → F0.5 decoder',
    'Mechanism features (house-number shift, decoy and noise word roles), a French bge cross-encoder and the Qwen3.5 judge. Its own France scored below F6 on the leaderboard, so tonight it only proposes FILL pairs.')
svg.append(f'<text transform="translate(24 {(50 + y_sep) / 2:.0f}) rotate(-90)" class="lane" text-anchor="middle">US + INDIA · 85% OF THE SCORE</text>')
svg.append(f'<text transform="translate(24 {(F0 + y_r) / 2:.0f}) rotate(-90)" class="lane" text-anchor="middle">FRANCE · 15% OF THE SCORE</text>')

# ---------------- output column ----------------
ya = y_sep - 90
idx = len(svg)
box('asm', XF, ya, 265, 'io', 'Assemble + check', ['US/IN ← combiner A + U1', '  4,988,205 pairs', 'France ← F6 picks + rules', '  871,519 pairs'], extra=64)
x0, y0, w0, h0 = B['asm']
for j, c in enumerate(['1,732,544 S1 rows', 'no vendor used twice', '≤ 11 per S1, per-source caps', 'official validator: PASS']):
    svg.append(f'<text x="{x0 + 10}" y="{y0 + h0 - 64 + 18 + 14 * j:.0f}" class="d"><tspan fill="var(--rs)" font-weight="700">✓</tspan> {E(c)}</text>')
y_s = box('sub', XF, y0 + h0 + 30, 265, 'out', 'Submission #1', ['matching_results_', 'SUB1_Au1_FRf6repro.tsv', 'md5 6fec4715…3d210d00'])
arrow([bm('asm'), tm('sub')])
sx, sy, sw = XF, y_s + 30, 265
arrow([bm('sub'), (sx + sw / 2, sy)])
rows = [('F6 measured', '0.98725', 0.9868, 0.98725, 'var(--f6s)'), ('+ combiner A', '+0.0012', 0.98725, 0.98845, 'var(--os)'),
        ('+ U1 prior', '+0.0001', 0.98845, 0.98855, 'var(--os)'), ('+ France rules', '+0.0006', 0.98855, 0.98915, 'var(--rs)'),
        ('= #1', '≈0.9892', 0.9868, 0.98915, 'var(--ink)')]
vmin, vmax, bx0, bw = 0.9868, 0.9906, sx + 142, 112
X = lambda v: bx0 + (v - vmin) / (vmax - vmin) * bw
top = sy + 48; rh = 21; hgt = 48 + rh * len(rows) + 62
svg.append(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{hgt}" rx="6" fill="var(--iof)" stroke="var(--ios)" stroke-width="1.3"/>'
           f'<text x="{sx + 10}" y="{sy + 21}" class="t">Estimated leaderboard</text>')
for j, (lab, val, a, b, col) in enumerate(rows):
    yy = top + rh * j
    svg.append(f'<text x="{sx + 10}" y="{yy + 11}" class="d">{E(lab)}</text><text x="{bx0 - 8}" y="{yy + 11}" class="m" text-anchor="end" fill="{col}">{E(val)}</text>'
               f'<rect x="{X(a):.1f}" y="{yy + 2}" width="{max(2.5, X(b) - X(a)):.1f}" height="11" rx="2" fill="{col}"/>')
yr = top + rh * len(rows) + 4
svg.append(f'<text x="{sx + 10}" y="{yr + 9}" class="d">likely</text><text x="{bx0 - 8}" y="{yr + 9}" class="ax" text-anchor="end" fill="var(--ink)">0.9886–0.9894</text>'
           f'<line x1="{X(0.9886):.1f}" y1="{yr + 5}" x2="{X(0.9894):.1f}" y2="{yr + 5}" stroke="var(--ink)" stroke-width="1.5"/>'
           f'<line x1="{X(0.9886):.1f}" y1="{yr}" x2="{X(0.9886):.1f}" y2="{yr + 10}" stroke="var(--ink)" stroke-width="1.5"/><line x1="{X(0.9894):.1f}" y1="{yr}" x2="{X(0.9894):.1f}" y2="{yr + 10}" stroke="var(--ink)" stroke-width="1.5"/>')
xl = X(0.9903)
svg.append(f'<line x1="{xl:.1f}" y1="{top - 8}" x2="{xl:.1f}" y2="{yr + 16}" stroke="var(--xs)" stroke-width="1.2" stroke-dasharray="3 3"/>'
           f'<text x="{xl + 4:.1f}" y="{top - 13}" class="al" text-anchor="end" fill="var(--xs)">LB top 0.9903</text>')
for v in (0.987, 0.988, 0.989, 0.990):
    svg.append(f'<text x="{X(v):.1f}" y="{yr + 32}" class="ax" text-anchor="middle">{f'{v:.3f}'[1:]}</text><line x1="{X(v):.1f}" y1="{yr + 18}" x2="{X(v):.1f}" y2="{yr + 22}" stroke="var(--line)"/>')
svg.append(f'<text x="{sx + 10}" y="{sy + hgt - 9}" class="d">LB = 0.3827·US + 0.4675·IN + 0.1498·FR</text>')

# ---------------- arrows ----------------
arrow([rm_('io_us'), lm('ret_us')])
arrow([rm_('ret_us'), (XC, rm_('ret_us')[1])])
arrow(hvh((XC + 250, lm('lgb_us')[1]), lm('lgb_us'), 689))
arrow([bm('lgb_us'), tm('rule_us')])
arrow(hvh(rm_('rule_us'), (XE + 12, lm('z1')[1]), 896))
svg.append(f'<text transform="translate(889 {(rm_("rule_us")[1] + lm("z1")[1]) / 2:.0f}) rotate(-90)" class="al" text-anchor="middle">F6 p · scores · decisions</text>')
xr = XE + 335 + 13
arrow(hvh(rm_('z5'), (XF, y0 + 24), xr))
arrow(hvh(rm_('cap'), (XF, y0 + h0 - 40), xr))
arrow([rm_('io_fr'), (XB, rm_('io_fr')[1])])
arrow(hvh(rm_('can_fr'), lm('core_fr'), XC + 3))
arrow(hvh(rm_('core_fr'), lm('match_fr'), 689))
arrow(hvh(rm_('match_fr'), (XE + 12, lm('r1')[1]), 890))
arrow(hvh(rm_('ours_fr'), (XE + 12, lm('fill')[1]), 893), dash=True, stroke='var(--os)')

H = max(y_r + 10, B['ours_fr'][1] + B['ours_fr'][3], sy + hgt) + 20
defs = ('<defs>' + ''.join(f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{c}"/></marker>'
                           for i, c in (('ah', 'var(--line)'), ('aho', 'var(--os)'), ('ahr', 'var(--rs)'))) + '</defs>')
SVG = f'<svg viewBox="0 0 {W} {H:.0f}" role="img" aria-label="Architecture of submission 1">{defs}' + '\n'.join(svg) + '</svg>'
bad = [k for k, (x, y, w, h) in B.items() if y + h > H or x + w > W]
print('H', round(H), 'y_z', round(y_z), 'y_sep', round(y_sep), 'y_r', round(y_r), 'ours_fr', [round(v) for v in B['ours_fr']], 'fill', [round(v) for v in B['fill']], 'asm', [round(v) for v in B['asm']], 'wf_end', round(sy + hgt), 'out-of-bounds', bad)
open(sys.argv[1], 'w').write(open(sys.argv[2]).read().replace('%%SVG%%', SVG))
