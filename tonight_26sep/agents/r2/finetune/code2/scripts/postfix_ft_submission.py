"""Post-processing of the fine-tuned-e5 submission (25 Sep 2026), reproducing
output/dense_ft/matching_results_ftfix.tsv and matching_results_hybrid.tsv.
1. France cross-city filter: drop a France pair when the vendor address names one of the 15 French test cities and not
   the S1's own city (S1 city = first known city found in the S1 address). The fine-tuned model produced 7,199 such
   pairs (0.86% of France pairs) vs 421 (0.05%) for the zero-shot submission.
2. Cap every S1 at 11 matches (the training maximum), keeping the highest calibrated probabilities (pair_probs.parquet).
3. Hybrid: fine-tuned (1+2) for US/India, zero-shot submission 1 for France.
Usage: python postfix_ft_submission.py FT_MATCHING PAIR_PROBS SUB1_MATCHING TEST_DIR OUT_DIR"""
import sys, duckdb
ft, probs, sub1, test_dir, out_dir = sys.argv[1:6]
con = duckdb.connect(); con.execute("SET threads=4")
rd = lambda p: f"read_csv('{p}', delim='\t', header=true, quote='', escape='', all_varchar=true)"
ex = lambda p: f"SELECT s1, trim(x) v FROM (SELECT source1_entity_id s1, unnest(string_split(coalesce(matched_entity_ids,''), ',')) x FROM {rd(p)}) WHERE trim(x)<>''"
con.execute(f"CREATE TABLE t1 AS SELECT entity_id, country, business_address addr, row_number() OVER () rn FROM {rd(test_dir + '/test_source1.tsv')}")
con.execute(f"CREATE TABLE tv AS SELECT entity_id, business_address addr FROM {rd(test_dir + '/test_source2.tsv')} UNION ALL SELECT entity_id, business_address FROM {rd(test_dir + '/test_source3.tsv')}")
con.execute(f"CREATE TABLE ftp AS {ex(ft)}"); con.execute(f"CREATE TABLE sub AS {ex(sub1)}")
cities = ['bordeaux', 'nantes', 'lille', 'tourcoing', 'dunkerque', 'roubaix', 'calais', 'nazaire', 'pessac', 'testedebuch',
          'merignac', 'capferret', 'pornic', 'herblain', 'escoublac']
na = lambda c: f"regexp_replace(lower(strip_accents(coalesce({c},''))), '[^a-z]', '', 'g')"
case = "CASE " + " ".join(f"WHEN strpos({na('addr')}, '{k}')>0 THEN '{k}'" for k in cities) + " END"
other = " OR ".join(f"(strpos(va,'{k}')>0 AND ck<>'{k}')" for k in cities)
con.execute(f"CREATE TABLE s1c AS SELECT entity_id, {case} ck FROM t1 WHERE country='France'")
con.execute(f"""CREATE TABLE drop1 AS WITH p AS (SELECT x.s1, x.v, s.ck, {na('tv.addr')} va FROM ftp x JOIN s1c s ON s.entity_id=x.s1
   JOIN tv ON tv.entity_id=x.v WHERE s.ck IS NOT NULL) SELECT s1, v FROM p WHERE strpos(va, ck)=0 AND ({other})""")
con.execute("CREATE TABLE ftp2 AS SELECT * FROM ftp ANTI JOIN drop1 USING(s1,v)")
con.execute(f"CREATE TABLE pr AS SELECT s1_id s1, cand_id v, cal FROM read_parquet('{probs}')")
con.execute("""CREATE TABLE ftp3 AS SELECT s1, v FROM (SELECT f.s1, f.v, row_number() OVER (PARTITION BY f.s1 ORDER BY coalesce(p.cal,0) DESC, f.v) r
   FROM ftp2 f LEFT JOIN pr p USING(s1,v)) WHERE r<=11""")
con.execute("""CREATE TABLE hyb AS SELECT f.s1, f.v FROM ftp3 f JOIN t1 ON t1.entity_id=f.s1 WHERE t1.country<>'France'
   UNION ALL SELECT m.s1, m.v FROM sub m JOIN t1 ON t1.entity_id=m.s1 WHERE t1.country='France'""")
for tab, name in (('ftp3', 'matching_results_ftfix.tsv'), ('hyb', 'matching_results_hybrid.tsv')):
    con.execute(f"""COPY (SELECT t.entity_id AS source1_entity_id, coalesce(g.ids,'') AS matched_entity_ids FROM t1 t
      LEFT JOIN (SELECT s1, string_agg(v, ',' ORDER BY v) ids FROM {tab} GROUP BY s1) g ON g.s1=t.entity_id ORDER BY t.rn)
      TO '{out_dir}/{name}' (HEADER, DELIMITER '\t', QUOTE '')""")
    print(name, con.execute(f"SELECT count(*) FROM {tab}").fetchone()[0], 'pairs')
print('france cross-city dropped', con.execute("SELECT count(*) FROM drop1").fetchone()[0])
