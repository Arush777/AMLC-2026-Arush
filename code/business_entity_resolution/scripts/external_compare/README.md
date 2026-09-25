Label-free comparison of submission files (25 Sep 2026). No data or submission files are stored here.
- build_cal.py: labelled hard train pairs (top non-matching e5 candidate = decoy/sibling; random, not-retrieved and low-rank true pairs) for measuring an LLM judge.
- analyze_judge.py: judge accuracy on hidden known-answer train items + per-agreement-pattern judge rates (Rogan-Gladen correction).
- est3.py / est4.py: per-entity Monte Carlo of macro F0.5 per file from per-pattern truth rates; est4 fits the rate scale to two known leaderboard scores.
Judges (Claude Haiku / Sonnet sub-agents) saw only the two records and 12 labelled train examples, never which file proposed a pair.
