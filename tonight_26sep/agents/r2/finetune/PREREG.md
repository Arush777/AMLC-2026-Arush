# Pre-registered gates (written BEFORE any result), agent r2/finetune, 26 Sep 2026

## EXP-C — canonical-view judge ("train on normalised inputs"), registered 18:27 IST
Question: does a Qwen3.5 judge TRAINED on normalised (canonical-view) US pairs and applied to canonical-view India pairs
transfer to the unseen country better than the raw-text US judge (xw-q35-us), with or without the inference-time noise strip?
- Canonical view = normaliser output only (name_translit | addr_tokens_translit; see build_canon.py). No India labels used
  to build it; nothing tuned on India.
- Judge: fresh LoRA on Qwen3.5-4B, the SAME 200k US pairs and hyper-parameters as xw-q35-us (LR 1e-4, BS 64, MAXLEN 128,
  r16/a32, 1 epoch, seed 0), only the text view differs. Scoring NO_MASK=1 as production.
- Evaluation = India rehearsal, exact Q_India LOCO recipe (train US only, 300k universe, fixed folds), 1,353,108 LLM pairs.
- Arms: C1 = canonical logit replaces the raw logit; C2 = mean(noise-strip-A raw logit, canonical logit).
- Baselines (local re-runs, gates/noise): base 0.96769; A (noise strip) 0.97117; US OOF 0.98654.
- GATE (per arm): India macro F0.5 >= 0.97217 (= A + 0.0010) AND India mean precision >= 0.990 AND US OOF >= 0.98604.
  Either arm passing => "training on normalised inputs helps". Pair-level AUC (US val, India H1 val) reported, not gated.

## EXP-F — France-route canonical judge (production; runs only if EXP-C passes), registered 18:40 IST
- Fresh canonical-view LoRA on exactly xw-q35-pr's 500k US+IN training rows (ce/train_pairs split=train, first 500k),
  same hyper-parameters; view = EXP-C view + France-safe state rule (trailing département/région replaced by the
  norm_v2 région; US/IN records unchanged by the rule, checked 0.0%). Score fr_test (1,826,799) + w50_oof (1,871,521).
- Checks: US/IN val AUC >= 0.9977 (xw-q35-pr 0.9982 - 0.0005). France-route fusion (fv2 recipe, the EXP-C winning arm's
  combination) US/IN CV >= 0.98883 (v2 0.98913 - 0.0003). France is label-free: report pairs/S1, empty rate and the
  decoy-recipe (D1) acceptance; the France LB probe is the lead's call. Nothing is tuned on France.

## EXP-M — more US data (fallback if EXP-C fails), registered 18:40 IST
- Continue xw-q35-us (warm, LR 5e-5, 1 epoch, BS 64) on 200k NEW US pairs (S1 outside the LOCO universe and outside
  xw-q35-us's training S1; positives + 4 hardest stock-cosine negatives; positive share matched to 0.387).
- Arms: M1 = new judge on raw rehearsal pairs (vs base 0.96769); M2 = new judge with the honorific strip (vs A 0.97117).
- GATE: M2 India F0.5 >= 0.97217 AND precision >= 0.990 AND US OOF >= 0.98604 => "more source data helps the unseen
  country". "Helps US in-domain" if US OOF (fusion CV) >= 0.98654 + 0.0005.

## EXP-C' — control for EXP-C: the RAW judge (xw-q35-us) scoring the canonical view (no training), registered 18:55 IST
(registered after seeing EXP-C's pair-level val AUC — canonical judge alone in_h1_true 0.98600 vs A 0.99300, mean(A,canon)
0.99358 — but BEFORE any LOCO result of C1/C2 and before any C' score exists)
- Arms: C'1 = xw-q35-us logit on canonical text replaces the raw logit; C'2 = mean(A logit, C'1 logit).
- GATE: same as EXP-C (India >= 0.97217, precision >= 0.990, US OOF >= 0.98604).
- Reading: if C2 passes and C'2 >= C2 - 0.0005, the canonical view helps WITHOUT training (inference-only view ensemble);
  if C2 passes and C'2 < C2 - 0.0005, training on the canonical view is what helps.

## EXP-C arm C3 (added 19:12 IST, before any C1/C2/C3 fusion result exists)
- C3 = the two views as SEPARATE fusion features: sim_ce* from A (raw judge + noise strip) and sim_ce2* from the canonical
  judge (same sigmoid/rank/gap transform; code copy code2/ with 3 extra BLOCK_SIMS columns, nothing else changed).
- Same gate: India >= 0.97217 AND precision >= 0.990 AND US OOF >= 0.98604.
