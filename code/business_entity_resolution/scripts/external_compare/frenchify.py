"""Frenchify labelled US training pairs for the cross-encoder (TRAIN data only; no test records are used).
For each US S1 of ce/train_pairs.parquet (positives + hard negatives), build French-looking texts for the S1 and each of
its candidate records, label unchanged. Mappings are deterministic per S1 (hash) and label-blind:
  city -> one of the 15 French cities (+ its region / departement), S1 street -> French street name + type,
  business words EN->FR (same dictionary both sides, so decoy words stay decoy words), legal form -> French form,
  house numbers n -> (n % 300) + 1 (keeps equality and small shifts).
A record keeps the S1's French street / city when its own street / city is similar to the S1's (ratio >= .6), else it
gets a hashed different one. Vendor-side French noise at the rates measured on real French vendor records:
region 33% / departement 32% / neither 35%, UPPERCASE 14%, N°/No 8%, # 3%, street-type abbreviations, legal-form
variants, (FRANCE)/France 7%, Ets 2%, accent stripping 30%."""
import re, sys, zlib, random, unicodedata, difflib, polars as pl
R = '/data/amlc'
CITY = {'Lille': 'Nord', 'Roubaix': 'Nord', 'Tourcoing': 'Nord', 'Dunkerque': 'Nord', 'Calais': 'Pas-de-Calais', 'Bordeaux': 'Gironde',
        'Mérignac': 'Gironde', 'Pessac': 'Gironde', 'La Teste-de-Buch': 'Gironde', 'Lège-Cap-Ferret': 'Gironde', 'Nantes': 'Loire-Atlantique',
        'Saint-Nazaire': 'Loire-Atlantique', 'Saint-Herblain': 'Loire-Atlantique', 'Pornic': 'Loire-Atlantique', 'La Baule-Escoublac': 'Loire-Atlantique'}
REGION = {'Nord': 'Hauts-de-France', 'Pas-de-Calais': 'Hauts-de-France', 'Gironde': 'Nouvelle-Aquitaine', 'Loire-Atlantique': 'Pays de la Loire'}
CITIES = list(CITY)
STREETS = ['Victor Hugo', 'Jean Jaurès', 'Pasteur', 'de la République', 'Gambetta', 'Nationale', 'de la Gare', "de l'Église", 'du Général de Gaulle',
           'des Écoles', 'du Moulin', 'de la Mairie', 'Voltaire', 'Jean Moulin', 'de Paris', 'Carnot', 'Émile Zola', 'des Lilas', 'du Château',
           'de la Paix', 'Foch', 'de Verdun', 'Anatole France', 'des Tilleuls', 'du Stade', 'de la Liberté', 'Jules Ferry', 'des Roses', 'du Port',
           'Saint-Martin', 'de Bretagne', 'des Acacias', 'Léon Blum', 'du Marché', 'des Fleurs', 'Pierre Curie', 'Henri Barbusse', 'de la Poste',
           'Louis Pasteur', 'des Vignes', 'du Commerce', 'de la Fontaine', 'Charles de Gaulle', 'Paul Bert', 'des Peupliers', 'Molière', 'Racine',
           'Albert Camus', 'de Lattre de Tassigny', 'Jean Mermoz', 'des Pins', 'de la Mer', 'des Mouettes', 'du Maréchal Leclerc', 'Nicolas Appert',
           'de Strasbourg', 'de Lyon', 'Gustave Eiffel', 'des Chênes', 'de la Forêt', 'Montesquieu', 'Rabelais', 'Sainte-Catherine', 'du Canal',
           'de Denain', 'Brémontier', 'de Ségur', 'Turgot', 'Achille Testelin', 'Pierre Mauroy', 'Bayard', 'Duguesclin', 'des Poilus', 'Solférino']
TYPES = [('Rue', 0.60), ('Avenue', 0.12), ('Allée', 0.06), ('Boulevard', 0.05), ('Impasse', 0.03), ('Route', 0.03), ('Place', 0.03),
         ('Chemin', 0.03), ('Cours', 0.02), ('Quai', 0.015), ('Square', 0.015)]
ABBR = {'Rue': ['R.', 'R', 'RUE', 'Rue'], 'Avenue': ['Av.', 'AV.', 'Ave', 'AVENUE', 'Avenue'], 'Allée': ['All.', 'ALL.', 'Allée', 'ALLÉE'],
        'Boulevard': ['Bd', 'BD', 'Bld', 'BOULEVARD', 'Boulevard'], 'Impasse': ['Imp.', 'IMP', 'Impasse'], 'Route': ['Rte', 'RTE.', 'Route'],
        'Place': ['Pl.', 'PL.', 'Place'], 'Chemin': ['Ch.', 'CH.', 'Chem.', 'Chemin'], 'Cours': ['Crs', 'COURS', 'Cours'], 'Quai': ['Qu.', 'QUAI', 'Quai'],
        'Square': ['Sq.', 'SQUARE', 'Square']}
LEGAL_FR = [('SARL', .28), ('SAS', .20), ('EURL', .065), ('SA', .05), ('SASU', .04), ('SCI', .03), ('', .335)]
LEGAL_VAR = {'SARL': ['SARL', 'Sarl', 'S.A.R.L.', 'sarl', 'Sàrl'], 'SAS': ['SAS', 'S.A.S.', 'S.A.S', 'Sas'], 'EURL': ['EURL', 'E.U.R.L.', 'Eurl'],
             'SA': ['SA', 'S.A.'], 'SASU': ['SASU', 'S.A.S.U.'], 'SCI': ['SCI', 'S.C.I.']}
EN_LEGAL = {'inc', 'llc', 'corp', 'corporation', 'incorporated', 'co', 'ltd', 'limited', 'pvt', 'private', 'llp', 'lp', 'pc', 'pllc', 'plc', 'opc', 'company'}
WORDS = {'school': 'École', 'club': 'Club', 'center': 'Centre', 'centre': 'Centre', 'association': 'Association', 'society': 'Société', 'clinic': 'Clinique',
         'pharmacy': 'Pharmacie', 'home': 'Maison', 'house': 'Maison', 'group': 'Groupe', 'services': 'Services', 'service': 'Service', 'partners': 'Associés',
         'associates': 'Associés', 'brothers': 'Frères', 'sons': 'Fils', 'holdings': 'Participations', 'holding': 'Holding', 'trading': 'Négoce',
         'consulting': 'Conseil', 'consultants': 'Conseil', 'consultancy': 'Conseil', 'enterprises': 'Entreprises', 'enterprise': 'Entreprise',
         'international': 'International', 'union': 'Union', 'committee': 'Comité', 'foundation': 'Fondation', 'medical': 'Médical', 'dental': 'Dentaire',
         'health': 'Santé', 'care': 'Soins', 'sports': 'Sportive', 'sport': 'Sport', 'friends': 'Amis', 'family': 'Famille', 'federation': 'Fédération',
         'church': 'Église', 'market': 'Marché', 'garden': 'Jardin', 'gardens': 'Jardins', 'farm': 'Ferme', 'farms': 'Fermes', 'bakery': 'Boulangerie',
         'hotel': 'Hôtel', 'research': 'Recherche', 'technology': 'Technologie', 'technologies': 'Technologies', 'software': 'Logiciel', 'media': 'Médias',
         'insurance': 'Assurance', 'construction': 'Construction', 'builders': 'Bâtisseurs', 'development': 'Développement', 'developers': 'Développement',
         'law': 'Droit', 'institute': 'Institut', 'academy': 'Académie', 'college': 'Collège', 'university': 'Université', 'hospital': 'Hôpital',
         'nursing': 'Soins', 'the': '', 'of': 'de', 'and': 'et', '&': '&', 'solutions': 'Solutions', 'systems': 'Systèmes', 'global': 'Global',
         'national': 'National', 'american': 'Français', 'united': 'Unis', 'first': 'Premier', 'new': 'Nouveau', 'royal': 'Royal', 'grand': 'Grand',
         'music': 'Musique', 'water': 'Eau', 'energy': 'Énergie', 'transport': 'Transport', 'logistics': 'Logistique', 'finance': 'Finance',
         'capital': 'Capital', 'investment': 'Investissement', 'investments': 'Investissements', 'properties': 'Immobilier', 'realty': 'Immobilier',
         'restaurant': 'Restaurant', 'cafe': 'Café', 'studio': 'Studio', 'studios': 'Studios', 'design': 'Design', 'art': 'Art', 'arts': 'Arts',
         'auto': 'Auto', 'automotive': 'Automobile', 'repair': 'Réparation', 'cleaning': 'Nettoyage', 'fitness': 'Forme', 'yoga': 'Yoga',
         'church': 'Église', 'ministries': 'Ministères', 'community': 'Communauté', 'youth': 'Jeunesse', 'senior': 'Seniors', 'children': 'Enfants',
         "children's": 'Enfants', 'women': 'Femmes', 'veterans': 'Anciens', 'local': 'Local', 'no': 'N°', 'labs': 'Laboratoires', 'lab': 'Laboratoire'}
US_TYPES = {'street', 'st', 'avenue', 'ave', 'av', 'road', 'rd', 'drive', 'dr', 'lane', 'ln', 'way', 'court', 'ct', 'circle', 'cir', 'boulevard', 'blvd',
            'place', 'pl', 'trail', 'trl', 'parkway', 'pkwy', 'highway', 'hwy', 'terrace', 'ter', 'saint', 'run', 'loop', 'path', 'pike', 'square', 'sq'}
def h(*x): return zlib.crc32('|'.join(map(str, x)).encode())
def pick(weighted, key):
    r = (h(key) % 10000) / 10000; acc = 0
    for v, w in weighted:
        acc += w
        if r < acc: return v
    return weighted[-1][0]
def strip_acc(s): return ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))
def core(s): return re.sub('[^a-z]', '', strip_acc((s or '').lower()))
US_STATES = {'al','ak','az','ar','ca','co','ct','de','fl','ga','hi','id','il','in','ia','ks','ky','la','me','md','ma','mi','mn','ms','mo','mt','ne','nv','nh','nj','nm','ny','nc','nd','oh','ok','or','pa','ri','sc','sd','tn','tx','ut','vt','va','wa','wv','wi','wy','dc','alabama','alaska','arizona','arkansas','california','colorado','connecticut','delaware','florida','georgia','hawaii','idaho','illinois','indiana','iowa','kansas','kentucky','louisiana','maine','maryland','massachusetts','michigan','minnesota','mississippi','missouri','montana','nebraska','nevada','new hampshire','new jersey','new mexico','new york','north carolina','north dakota','ohio','oklahoma','oregon','pennsylvania','rhode island','south carolina','south dakota','tennessee','texas','utah','vermont','virginia','washington','west virginia','wisconsin','wyoming','district of columbia'}
def parse_addr(a):
    """US address -> (number or None, street words, city, state)."""
    a = (a or '').strip()
    if not a or a.lower() in ('none', 'null', '<null>'): return None, '', '', ''
    parts = [p.strip() for p in a.split(',') if p.strip() and p.strip().lower() not in ('null', '<null>', 'none')]
    num, street, city, state = None, '', '', ''
    for p in parts:
        m = re.match(r'^[#]?\s*(\d+)[-\s]?[A-Za-z]?\b\s*(.*)$', p)
        if m and num is None and not street:
            num = int(m.group(1)); street = m.group(2); continue
        if not street and re.search(r'\b(' + '|'.join(US_TYPES) + r')\b', p.lower()): street = p; continue
    rest = [p for p in parts if not re.match(r'^[#]?\s*\d', p) and p != street and not re.match(r'^(unit|apt|pmb|po box|fl|suite|#|n/a)', p.lower())]
    st_ = [p for p in rest if p.lower().strip('.') in US_STATES]
    cand = [p for p in rest if p.lower().strip('.') not in US_STATES]
    state = st_[0] if st_ else ''
    city = cand[-1] if cand else ''
    city = re.sub(r'\b(city|cdp|township|village of)\b', '', city, flags=re.I).strip() or city
    sw = ' '.join(w for w in re.findall(r'[A-Za-z0-9]+', street) if w.lower() not in US_TYPES)
    return num, sw, city, state
def fr_name(name, legal_key, vendor, rnd):
    toks = re.findall(r"[\w'&!\.\-]+", name or '')
    out, had_legal = [], False
    for t in toks:
        tl = strip_acc(t.lower()).strip('.,()[]').replace('.', '')
        if tl in EN_LEGAL: had_legal = True; continue
        w = WORDS.get(tl)
        if w is None: out.append(t if not t.isupper() else t)
        elif w: out.append(w.upper() if t.isupper() and len(t) > 1 else w)
    base = legal_key
    if vendor:
        if had_legal or rnd.random() < .2: form = rnd.choice(LEGAL_VAR.get(base, [''])) if base else ''
        else: form = ''
    else: form = base
    s = ' '.join(out + ([form] if form else []))
    if vendor:
        r = rnd.random()
        if r < .04: s += ' (FRANCE)'
        elif r < .07: s += ' France'
        if rnd.random() < .02: s = 'Ets ' + s
    return re.sub(r'\s+', ' ', s).strip()
def frenchify(s1_name, s1_addr, v_name, v_addr, s1_id, cand_id):
    rnd = random.Random(h(s1_id, cand_id))
    n1, st1, c1, _ = parse_addr(s1_addr); n2, st2, c2, _ = parse_addr(v_addr)
    city = CITIES[h(s1_id, 'city') % len(CITIES)]; dep = CITY[city]; reg = REGION[dep]
    stype = pick(TYPES, (s1_id, 'type')); sname = STREETS[h(s1_id, 'street', core(st1)) % len(STREETS)]
    legal = pick(LEGAL_FR, (s1_id, 'legal'))
    # S1 text
    num1 = (n1 % 300) + 1 if n1 is not None else None
    a1 = f'{num1} {stype} {sname}' if num1 else f'{stype} {sname}'
    s1_parts = [a1, city, reg] if h(s1_id, 'order') % 10 else [city, reg, a1]
    t1 = f"{fr_name(s1_name, legal, False, rnd)} | {', '.join(s1_parts)}"
    # record text
    nm2 = fr_name(v_name, legal, True, rnd)
    if n2 is None and not st2 and not c2: return t1, nm2          # empty / null address stays empty
    def _same_street(x, y):
        if not x or not y: return False
        dx, dy = re.sub(r'\D', '', x), re.sub(r'\D', '', y)
        if dx and dx == dy: return True                              # numbered streets: 85th / 85rd / 85 St
        tx = {t for t in re.findall(r'[a-z]{4,}', strip_acc(x.lower()))}; ty = {t for t in re.findall(r'[a-z]{4,}', strip_acc(y.lower()))}
        if tx & ty: return True                                      # a shared street word
        return difflib.SequenceMatcher(None, core(x), core(y)).ratio() >= .55
    same_st = _same_street(st1, st2)
    vname = sname if same_st else STREETS[h(s1_id, 'street', core(st2)) % len(STREETS)]
    vtype = stype if same_st else pick(TYPES, (s1_id, 'vtype', core(st2)))
    same_c = (not c2) or (bool(c1) and difflib.SequenceMatcher(None, core(c1), core(c2)).ratio() >= .6)
    vcity = city if same_c else CITIES[h(s1_id, 'vcity', core(c2)) % len(CITIES)]
    if same_st and core(st1) != core(st2) and len(vname) > 4 and rnd.random() < .7:   # keep a typo when the source street had one
        idx = [i for i in range(1, len(vname) - 1) if vname[i].isalpha() and vname[i + 1].isalpha()]
        if idx: i = rnd.choice(idx); vname = vname[:i] + vname[i + 1] + vname[i] + vname[i + 2:]
    num2 = (n2 % 300) + 1 if n2 is not None else None
    ab = rnd.choice(ABBR[vtype])
    street = f'{ab} {vname}' if st2 or num2 else ''
    if num2: street = (rnd.choice(['N° ', 'No ', 'NO ']) if rnd.random() < .08 else '# ' if rnd.random() < .03 else '') + f'{num2} {street}'
    r = rnd.random()   # region 33% / departement 32% / city only 35% (rates measured on real French vendor records)
    tail = [REGION[CITY[vcity]]] if r < .33 else ([CITY[vcity]] if r < .65 else [])
    parts = [p for p in [street, vcity] + tail if p]
    if rnd.random() < .3: rnd.shuffle(parts)
    a2 = ', '.join(parts)
    if rnd.random() < .14: a2 = a2.upper()
    if rnd.random() < .3: a2 = strip_acc(a2)
    return t1, f'{nm2} | {a2}' if a2 else nm2
if __name__ == '__main__':
    d = pl.read_parquet(f'{R}/ce/train_pairs.parquet')
    s1 = pl.read_parquet(f'{R}/norm/s1.parquet', columns=['entity_id', 'country', 'raw_name', 'raw_address']).rename({'entity_id': 's1_id', 'raw_name': 'n1', 'raw_address': 'a1'})
    v = pl.concat([pl.read_parquet(f'{R}/norm/{t}.parquet', columns=['entity_id', 'raw_name', 'raw_address']) for t in ('s2', 's3')]).rename({'entity_id': 'cand_id', 'raw_name': 'n2', 'raw_address': 'a2'})
    d = d.join(s1, on='s1_id').filter(pl.col('country') == 'us').join(v, on='cand_id')
    rows = [frenchify(a, b, c, e, f, g) for a, b, c, e, f, g in zip(d['n1'].to_list(), d['a1'].to_list(), d['n2'].to_list(), d['a2'].to_list(), d['s1_id'].to_list(), d['cand_id'].to_list())]
    out = d.select('s1_id', 'cand_id', 'label', 'split').with_columns(pl.Series('text_a', [r[0] for r in rows]), pl.Series('text_b', [r[1] for r in rows]))
    out = out.with_columns(pl.concat_str([pl.lit('fr_'), pl.col('s1_id')]).alias('s1_id'))
    out.write_parquet(f'{R}/ce/train_pairs_fr.parquet'); print('frenchified US pairs', out.group_by('split', 'label').len().sort('split', 'label').to_dicts())
    smp = d.with_columns(pl.Series('fa', [r[0] for r in rows]), pl.Series('fb', [r[1] for r in rows])).sample(24, seed=5)
    for r in smp.iter_rows(named=True):
        print(f"\n[{'MATCH' if r['label'] else 'NON-MATCH'}]  S1 {r['n1']} | {r['a1']}\n              REC {r['n2']} | {r['a2']}\n   ->  FR S1 {r['fa']}\n       FR REC {r['fb']}")
