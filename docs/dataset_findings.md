# AMLC 2026 dataset findings (measured on the provided files, 2026-09-25)

Raw query output: eda_raw_output_1.txt, eda_raw_output_2.txt. Persisted DuckDB copy of all seven TSVs: scratchpad/amlc.duckdb (session scratch).

## Scale
| file | rows | countries |
|---|---|---|
| train S1 | 2,206,821 | US 1,323,633 / India 883,188 |
| train S2 | 5,034,616 | US 3,016,817 / India 2,017,799 |
| train S3 | 5,285,603 | US 3,170,056 / India 2,115,547 |
| train GT | 2,206,821 rows (one per S1), 7,638,365 pairs | |
| test S1 | 1,732,544 | India 809,986 / US 663,106 / France 259,452 |
| test S2 | 4,887,273 | India 47% / US 38% / France 14% |
| test S3 | 5,082,316 | India 47% / US 38% / France 14% |

## Ground-truth structure
- Singletons: 5.58% of S1. Match-count shares: 1: 5.4%, 2: 17.0%, 3: 24.1%, 4: 21.9%, 5: 14.6%, 6: 7.5%, 7: 2.9%, 8+: 1.1%, max 11. Mean 3.66 for non-singletons.
- 80.5% of S1 entities have records in both S2 and S3; 6.5% S2-only; 7.5% S3-only.
- Records per source per entity: 0: 13%, 1: 36%, 2: 30%, 3: 15%, 4: 5%, 5: 1% (S3 near-identical).
- Every matched vendor id has exactly one S1 parent (max parents = 1). One-parent constraint is exact.
- Orphans (vendor records matching no S1): S2 1,340,997 (26.6%), S3 1,340,857 (25.4%). Counts nearly identical across sources; 60/40 US/India like S1.
- Country agreement across GT pairs: 100.000%.
- US and India distributions identical to 3 decimals (singleton 5.58 vs 5.59; same histogram). One synthetic generator, country-agnostic noise.
- ID leakage: none. corr(numeric ids) 0.0001; row-position corr ~0.001; GT row order random.

## Field facts
- No empty names. Empty addresses 2.3–3.7% in S2/S3, 0 in S1. Literal "null" token in 2–3% of S2/S3 addresses.
- Indic script: S2 India names 23%, S3 India names 13%; S2/S3 India addresses 22–24% (mostly state names). S1 is 100% Latin.
- Accents: S2/S3 US names 6–7% (injected); France S1 names 16%, addresses 28% (genuine); France S2/S3 names 24%.
- Casing: S2 US addresses 90% ALL CAPS; S2 names 21% caps; S3 title case. S2 France addresses 29% caps.
- Junk tokens in names (--, <<, |, [, (, www., .com): 10–13% of S2/S3.
- Postal codes essentially absent in all countries (US 5-digit hits are street numbers; India 6-digit 0%; France 5-digit 0.5%).
- 68% of S1 addresses begin with a number. Address length: India 78 chars / 4.7 commas, US 35 / 2.2, France 50 / 2.0.
- S1 has zero exact (name,address) duplicates. Test per-country stats mirror train within ~1%.

## Name and address collisions in S1
- 1,520,684 distinct normalised names for 2,206,821 entities. 39% of S1 entities share their exact normalised name with another; 23% with ≥5 others; 15% with ≥20. Top: "primary care group" 253, "pediatric group" 222, "dental group" 205.
- Only 108,857 distinct name tokens. 3.8% of names contain a token with df≤3; 41% contain one with df≤100.
- 5.3% of S1 entities share an exact normalised address with another (max 14 at one address).
- US: only 0.9% share (name, city, state). Test S1 name-collision rate 37%.

## Matched-pair noise (10k sampled GT pairs)
| | S2 US | S2 India | S3 US | S3 India |
|---|---|---|---|---|
| exact normalised name | 31% | 17% | 30% | 17% |
| exact normalised address | 14% | 10% | 4% | 5% |
| vendor address empty | 5% | 3% | 4% | 3% |
| name token Jaccard mean | 0.71 | 0.52 | 0.70 | 0.56 |
| address token Jaccard mean | 0.64 | 0.76 | 0.48 | 0.61 |
- 14.3% of matched pairs have zero name-token overlap; 4.0% zero address overlap; 0.0% both zero.
- Leading street number equal in 83% (US) / 72–74% (India) of matched pairs where both sides have one.
- Zero-name-overlap causes: Indic script, domain form ("duttainternationalschool.com", "viprivate.c0m", "#BUSHSANTORO"), complete rename ("Universal Finance Private Limited" -> "Avitavowex"), former-name forms ("Belovera Sys f/k/a Big Seafood", "Nylavera+ formerly: Precision Legacy Old").
- Name edits seen: char scrambles ("Assboifcgaes"), accent injection ("Résorts"), digit substitution ("6yan", "50ftware"), suffix add/drop/move/reorder ("LLC Valley...", "Ltd-Pvt"), word drop, generic append ("Co", "Services", "Center"), hyphenation, double spaces, brackets, "M/s"/"Dr" prefixes.
- Address edits seen: casing; abbreviations (Rd/Dr/St/Ter; R./Imp./Ch./PL/Bd/Av in France); state full<->abbr (Texas/TX; TG/KA/MH/UP/OD/WB); state in Indic script; region dropped; component reorder; street number dropped; "1/2" inserted; prefixes "#", "##", "No", "H.NO", "A-", "0400"; "PO BOX" inserted; city typos; district inserted; plausible wrong state; "null"; number perturbation ("253"->"251").

## Orphan hardness
- Orphans share an exact normalised name with some same-country S1 entity 5–6% of the time (matched records: 29%); an exact address 0.0–0.4% (matched: 4–13%).
- Orphans duplicate each other less: 13–16% exact-name dups vs 35–37% among matched.

## France (test only)
- S1 name last tokens: sarl 73k, sas 52k, eurl 17k, sa 13k, sasu 11k, sci 8k, ei 4k. Vendors: "S.A.S.", "Sàrl", "SÀRL", suffix moved to front.
- Street types after number: rue 141k, avenue 26k, allée 9k, boulevard 7.6k, impasse 4.3k, route, place, chemin, cour(s), quai. Vendor abbreviations R., CH., PL, Imp., Bd, Av; "bis"/"ter"/"b" after numbers; "N°"/"Nº"/"#"/"(127)" prefixes.
- S1 gives region (Hauts-de-France, Nouvelle-Aquitaine, Pays de la Loire); vendors often give département (Nord, Gironde, Loire-Atlantique) or nothing. Same noise operators as US/India.

## France depth (test only; raw output in eda_raw_output_3_france.txt)
- Geography is closed and tiny: 3 régions (Hauts-de-France 101k, Nouvelle-Aquitaine 85k, Pays de la Loire 73k S1 rows), 4 départements (Nord, Gironde, Loire-Atlantique, Pas-de-Calais), 15 cities (Bordeaux, Nantes, Lille, Tourcoing, Dunkerque, Roubaix, Calais, Saint-Nazaire, Pessac, La Teste-de-Buch, Mérignac, Lège-Cap-Ferret, Pornic, La Baule-Escoublac, Saint-Herblain).
- S1 addresses: 96% have exactly 3 comma parts (number+street, city, région); 86% start with a number (US 86%, India 26%); S1 always has the région (100%) and never the département (0.3%).
- Vendor addresses: région present 32–35%, département 32%, neither 34–36%; 3% single-part (city or street only); cities upper-cased (S2) or lower-cased after the hyphen (S3: 'Saint-nazaire', 'La Teste-de-buch'); 'ST-NAZAIRE', 'ST.-NAZAIRE', 'LA TESTE DE BUCH', 'MERIGNAC' (accent dropped) variants; street abbreviations (R., AV., BD, PL, IMP., CH., ALL., RTE) in 20% of vendor addresses vs 3% of S1; 'bis'/'ter' in 3–5%.
- Names: 3.08 tokens / 19.4 chars (shortest of the three countries); uniqueness ratio 0.74 (US 0.78, India 0.64); 34% share an exact normalised name (US/India 39%), 6% share with ≥20 others; templates are city + generic + legal ('bordeaux club sarl' x205). First tokens: maison, ets, etablissements, bordeaux, centre, ecole, nantes, lille, association, amicale, federation, comite, club, union. Legal form present in 69% of S1 names and 55% of vendor names (SARL 73k, SAS 52k, EURL 17k, SA 13k, SASU 11k, SCI 8k, EI 4k); vendors also write 'S.A.S.', 'Sàrl', 'SÀRL' and move the form to the front.
- Accents: S1 France names use é, É, è, ç (genuine); vendor France names add Ç, À, à, È, ô, â, ë, Ô, ê, î, ï, û, ù (injected on random letters, e.g. 'Fïls', 'Sêction'); US vendor noise injects á, ó, í, ú, Á, Í, Ó, Ú. All disappear under NFKD + strip-combining, which S1 also gets, so the matcher never sees them.
- Encoding artefacts: C1 control chars (double-encoded '–' and '’') occur in 457–1,185 Indian addresses per file and in ≤5 French names; negligible and not French.
- S1 France address collisions 11% (shared 'Maison des Associations'-type addresses) vs 5% US/India: shared-address distinct-business negatives are twice as common in France.
- Conclusion: France is structurally the easiest country (short number-first addresses, closed city set, Latin script). Its only specific work is a small vocabulary (legal forms, street abbreviations, Saint/St, dehyphenation) and the missing-labels problem (no calibration data). India is the hard country (Indic scripts, 4.7-part addresses, lowest name uniqueness).
