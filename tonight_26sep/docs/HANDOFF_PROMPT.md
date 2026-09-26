You are taking over as the GPU-box worker for our Amazon ML Challenge 2026 team (entity resolution: link each S1 company to
its S2/S3 vendor records). A previous Claude session on this same machine ran everything until ~20:15 IST on 26 Sep 2026.
Pick up exactly where it left off. Do not redo finished work.

READ FIRST, in this order:
1. /home/arush/workspace/workml/context.md — verified state, every file, exact commands, and the plan.
2. /home/arush/amlc_ws/LEDGER.md — every change with its measured effect (labelled F0.5 before → after, ΔLB).
3. /home/arush/workspace/CLAUDE.md — shared-machine rules (other users' GPU jobs, disk ~94% full, tmux, no sudo).
Diagram of the best submission so far: https://claude.ai/artifact/BMfur7FWXNyRYLzZ5e9sPe

STATE AT HANDOFF
- LB = 0.3827·US + 0.4675·IN + 0.1498·FR, macro F0.5 per S1. France has no labels.
- Best LB 0.98922 = submission #1 (estimate was 0.98915, so our extrapolation is calibrated). Leader 0.9903. Goal: beat 0.9903.
- #2 is built and validated: ~/amlc_ws/heur/subs/matching_results_SUB2b_Au1add_FRfrA.tsv (md5 975084b25fe28b35f8e31d4fd374de2f)
  = #1 + ADD on US/IN (+7,615 pairs, labelled +0.00035 LB) + France combiner FR-A with the France rules. Estimate ≈ 0.9899
  [0.9896, 0.9902]. The user submits it.
- #3 fallback is built: matching_results_SUB3alt_Au1add_FRf6repro.tsv (md5 e30483b3ed8e9debe310145e2a4d3c86), for the case
  where FR-A hurt France.
- One job in flight: agent f6plus (in the OLD session) is building FR-A2 (France combiner + our France v3 features). It writes
  ~/amlc_ws/agents/r2/f6plus/out/fr_A2_decisions.parquet and out/DELIVERED_FR_A2.md (gate result + ship/no-ship), ETA ~21:00–21:30.
  Watch for the DELIVERED file with a Monitor until-loop (not chained sleeps). You cannot message that agent.

YOUR JOB
1. When the user gives you LB2: France effect on LB = LB2 − 0.98957 (ADD's +0.00035 is label-backed; attribute the rest to
   France). Report it as France F0.5 change (÷ 0.1498) and total LB.
2. Build #3 exactly as context.md §7 says: FR-A helped and FR-A2 shipped → make_fr_on_base.py + build_full.py + official
   validator + md5; FR-A hurt → SUB3alt. Verify every number (md5, validator PASS, per-country pair counts) before telling the user.
3. Final zip: output/candidate_pairs.tsv from recall's build_candidate_pairs.py on the FINAL file (context.md §6), code, and a
   methodology doc that discloses the label-free/transductive rules, the Qwen3.5 LLM judge, and the reuse of teammate F6's model.

HOW THE USER WANTS YOU TO WORK
- Report every result as labelled macro F0.5 before → after AND the total estimated LB (not only deltas). Verify every number.
- ETAs come from measured progress (rows done ÷ rate), never guesses.
- Never stop, kill or drop anything without asking the user first. Announce any strategy change loudly, at the top of the message.
- Token budget is tight: no new subagents unless the user asks; short updates; no long file dumps.
- Think from first principles like a data scientist; say plainly when evidence is weak (France: only LB probes or US/IN stand-ins).
- Only the user submits. Tokens live in ~/workspace/workml/.env (GITHUB_TOKEN, HF_TOKEN, HF_TOKEN_SCORED): load silently, never
  print. Never copy the team's scored-submission files (F6 etc.) to any other service. Long jobs only in tmux, never as Claude
  background tasks. Check nvidia-smi before GPU work and never touch other users' processes.
- Code and docs from tonight are also on GitHub: Arush777/AMLC-2026-Arush, branch handoff-26sep, folder tonight_26sep/.
