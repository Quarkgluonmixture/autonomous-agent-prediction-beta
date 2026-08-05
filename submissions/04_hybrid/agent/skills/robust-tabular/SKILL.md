---
name: robust-tabular
description: Builds reliable binary-classification probability submissions — a fast CatBoost floor, then a five-fold portfolio of boosted trees with native categorical handling, linear and spline models, an MLP, copula discriminants, and rank / hill-climbed / cross-fitted ensembles.
---

# Robust Tabular Portfolio

Use the supplied scripts without editing them.

## `scripts/quick_baseline.py`

Discovers the current train, test, and sample-submission files under `/work`; infers the ID and binary target; writes a prior fallback first; then attempts a fast CatBoost model. It always leaves `/work/quick_baseline.csv` when the sample schema is available.

## `scripts/run_portfolio.py`

Runs the full five-fold portfolio and prints one final `PORTFOLIO_MANIFEST` JSON line listing the absolute candidate files in cross-validation order, best first. Submit only paths from that manifest.

The candidates it writes:

- **Single models** — regularized logistic, spline logistic, ExtraTrees (plus a random-subspace variant), histogram gradient boosting, LightGBM, CatBoost, XGBoost, an MLP, and LDA/QDA on quantile-normalised features. The boosted models receive categorical columns **as categorical** (`cat_features` / `category` dtype), not as ordinal integers, and pick their own iteration count per fold by early stopping.
- **Combinations** — `blend` (probability mean of the CV-best two), `rank_top2` / `rank_top3` / `rank_near_best` (rank averages, since ROC AUC reads only the ordering), `hillclimb` (greedy weighted rank ensemble fitted on out-of-fold predictions) and `stack_cv` (the same idea with weights refitted inside every fold, so its reported score is not the score it was selected on).

It also writes `/work/handover.md` and `/work/pro_opt.py` for the optimizer stage.

A model that fails is recorded and skipped rather than taking the run down, and a wall-clock guard stops starting new models once the budget is spent, so the floor arrives early on large datasets.

Both scripts exclude solution, answer, truth, and ground-truth files from discovery. They preserve the sample-submission columns, order, and row count and clip finite probabilities to `[0, 1]`. CSVs are read through pyarrow: pandas segfaults with no traceback on at least one test file in this dataset family.
