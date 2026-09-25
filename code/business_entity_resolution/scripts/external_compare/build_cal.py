import duckdb
con=duckdb.connect(); con.execute("SET threads=8; SET memory_limit='40GB'")
R='/data/amlc'
con.execute(f"CREATE TABLE s1 AS SELECT entity_id, country, raw_name, raw_address FROM read_parquet('{R}/norm/s1.parquet')")
con.execute(f"CREATE TABLE v AS SELECT entity_id, country, raw_name, raw_address FROM read_parquet(['{R}/norm/s2.parquet','{R}/norm/s3.parquet'])")
con.execute(f"CREATE TABLE p AS SELECT a, b FROM read_parquet('{R}/parquet/pairs.parquet')")
con.execute(f"CREATE TABLE c AS SELECT s1_id, cand_id, sim_e5_full FROM read_parquet('{R}/dense/train_cands.parquet')")
con.execute("CREATE TABLE ss AS SELECT entity_id FROM s1 USING SAMPLE reservoir(400 ROWS) REPEATABLE (11)")
con.execute("""CREATE TABLE neg AS SELECT s1_id a, cand_id b, 'neg_top_nonmatch' kind FROM (
   SELECT c.*, row_number() OVER (PARTITION BY s1_id ORDER BY sim_e5_full DESC, cand_id) k
   FROM c SEMI JOIN ss ON ss.entity_id=c.s1_id ANTI JOIN p ON p.a=c.s1_id AND p.b=c.cand_id) WHERE k=1""")
con.execute("CREATE TABLE pos_rand AS SELECT a, b, 'pos_random' kind FROM p USING SAMPLE reservoir(200 ROWS) REPEATABLE (12)")
con.execute("CREATE TABLE pos_miss AS SELECT a, b, 'pos_not_retrieved' kind FROM (SELECT p.* FROM p ANTI JOIN c ON c.s1_id=p.a AND c.cand_id=p.b) USING SAMPLE reservoir(200 ROWS) REPEATABLE (13)")
con.execute("""CREATE TABLE cr AS SELECT s1_id, cand_id, row_number() OVER (PARTITION BY s1_id ORDER BY sim_e5_full DESC, cand_id) r
   FROM c WHERE s1_id IN (SELECT a FROM p USING SAMPLE reservoir(20000 ROWS) REPEATABLE (15))""")
con.execute("CREATE TABLE pos_low AS SELECT a, b, 'pos_rank_gt5' kind FROM (SELECT p.* FROM p JOIN cr ON cr.s1_id=p.a AND cr.cand_id=p.b WHERE cr.r>5) USING SAMPLE reservoir(200 ROWS) REPEATABLE (14)")
con.execute("""CREATE TABLE allc AS SELECT x.a, x.b, x.kind, (x.kind LIKE 'pos%') AS lbl, s1.country, s1.raw_name n1, s1.raw_address a1, v.raw_name n2, v.raw_address a2
  FROM (SELECT * FROM neg UNION ALL SELECT * FROM pos_rand UNION ALL SELECT * FROM pos_miss UNION ALL SELECT * FROM pos_low) x
  JOIN s1 ON s1.entity_id=x.a JOIN v ON v.entity_id=x.b""")
print(con.execute("SELECT kind, count(*), sum(lbl::INT) FROM allc GROUP BY 1 ORDER BY 1").fetchall())
con.execute(f"COPY allc TO '{R}/cmp/train_labelled_pool.parquet' (FORMAT parquet)")
