# Competition notes

Snapshot date: 2026-07-13.

## Task

Each submitted agent receives exactly `train.csv`, `test.csv`, and
`sample_submission.csv` inside a Docker sandbox — no `target_col.txt`, no
`DATA.md`, no `solution.csv` (verified against the `kaggle_kaggle` wheel:
`Evaluation.__aenter__` writes only those three files). The target must be
inferred from the train/test column difference or the sample-submission
schema. The agent must inspect the dataset,
train models, submit prediction files for public feedback, and select final
submissions. Hidden evaluation uses datasets sampled from the same family as 16
visible synthetic binary-classification datasets.

## Official constraints

- Final deadline: 2026-08-06 23:59 UTC.
- Metric: ROC AUC.
- Runtime: 60 minutes per session.
- LLM budget: USD 2 per session.
- Prediction calls: at most 30 per session.
- Allowed harness tools: `run_command`, `write_file`, `edit_file`,
  `submit_predictions`, `select_submission`, and `get_status`, plus declared
  `agent_tool` subagents.
- The submission archive must contain `agent.yaml` at its root.
- The agent configuration follows Google ADK Agent Config with Kaggle sandbox
  restrictions.

## Baseline strategy

The starter is intentionally conservative:

1. Use one low-cost subagent call for a structured dataset profile.
2. Run the bundled profile script to identify feature types, missingness,
   identifier-like columns, class balance, and train/test drift.
3. Train deterministic scikit-learn baselines with cross-validated ROC AUC.
4. Submit a small, diverse set of credible models instead of exhausting all 30
   calls on leaderboard probing.
5. Prefer cross-validation stability over tiny public-score differences.
6. Select two complementary final submissions and confirm selection before the
   session ends.

## Early experiments

| Experiment | Change | Success criterion |
|---|---|---|
| E0 | Official sample agent | Valid archive and completed local evaluation |
| E1 | Starter prompt + profile skill | Valid predictions on all tested datasets |
| E2 | Extra Trees vs histogram gradient boosting | Higher median CV AUC without runtime failures |
| E3 | Probability blend | Better median held-out AUC than either component |
| E4 | Dataset-family routing | Improvement on at least 4 diverse visible datasets |

## Initial offline result

The deterministic scripts were run against `train_01` on 2026-07-13. This is a
mechanical pipeline check, not a tuned competition result.

| Candidate | 5-fold CV AUC (mean ± std) | Public AUC | Private AUC |
|---|---:|---:|---:|
| Extra Trees | 0.70139 ± 0.00762 | 0.70693 | 0.70315 |
| Histogram gradient boosting | 0.70540 ± 0.00628 | 0.70992 | 0.70742 |
| Equal-probability blend | — | 0.71169 | 0.70840 |

The Public/Private gap is small on this dataset, and the simple blend improves
both splits. The next meaningful test is reliability across several different
visible datasets, followed by the official agent evaluator once its dependencies,
container image, and API credentials are configured.

## Full visible-dataset sweep (2026-07-13)

`scripts/sweep_baselines.py` ran the deterministic skill pipeline on all 16
visible datasets: **zero failures**, 5–40 s per dataset. Current table:
`submissions/01_starter/output/sweep/summary.md` (v1 two-model run preserved in
`output/sweep_v1/`). Findings:

- v1 (ET + default HGB): HGB wins 12/16 Private; the exceptions are exactly the
  small datasets (≲2k rows) where default HGB collapses — and its poor CV
  correctly warns about it.
- v2/v3 upgrade (added regularized logistic, a heavily regularized HGB variant
  trained only when n<3000, and blend = mean of the two CV-best models):
  **+0.0056 mean Private AUC over v1 policy, improved on 8/16, regressed on 0/16.**
  Logistic alone is CV-best on 6/16 — this synthetic family has strong
  quasi-linear structure.
- Selection policy validated: finals = {CV-best single, blend} achieves the
  best candidate score on every dataset (mean oracle gap 0.00007).
- Public AUC tracks Private closely on all 16 (no public-probing trap in this
  family so far).
- Policy Private AUC range: 0.64 (train_13) – 0.96 (train_02); median ≈ 0.81.

## Main risks

- Public-score overfitting from using too many submissions.
- Leakage or identifier memorization in synthetic datasets.
- High-cardinality categorical features causing memory or runtime failures.
- Spending too much LLM budget on verbose EDA instead of executable modeling.
- Selecting the best public submission rather than a stable private candidate.
