---
name: tabular-competition
description: >-
  Profiles an unknown binary tabular dataset and trains reproducible,
  CPU-friendly baseline models with fold-safe preprocessing.
---

# Tabular competition skill

Use this skill before writing a large custom modeling program. Its scripts are
safe starting points, not a substitute for inspecting the dataset.

## Dataset profile

Run:

```text
run_skill_script(
  skill_name="tabular-competition",
  file_path="scripts/profile_dataset.py",
  args={"train": "train.csv", "test": "test.csv", "output": "dataset_profile.json"},
)
```

Both scripts infer the target automatically: explicit `--target` if given,
else `target_col.txt` if that file exists, else the single column present in
`train.csv` but not `test.csv`. Pass `--target` only if inference fails.

The skill runner executes scripts from a temporary directory, not from the
session working directory. The scripts handle this themselves: they locate the
data files automatically and write all outputs (profile JSON, prediction CSVs,
CV metrics) next to `train.csv`, i.e. into your working directory. Relative
paths in the examples above are correct as written — do not search the
filesystem for the script files or copy them around.

Read `dataset_profile.json`. Pay special attention to target balance,
identifier-like features, high-cardinality categoricals, missingness, and
train/test drift.

## Deterministic baselines

Run:

```text
run_skill_script(
  skill_name="tabular-competition",
  file_path="scripts/train_baselines.py",
  args={"train": "train.csv", "test": "test.csv", "sample": "sample_submission.csv", "output-dir": "baseline_outputs"},
)
```

The script fits fold-safe Extra Trees and histogram-gradient-boosting pipelines,
writes prediction CSVs matching the sample schema, and saves cross-validation
metrics. Treat the results as a reliability baseline. Inspect failures and adapt
modeling to the actual schema rather than blindly rerunning it.

## Optional feature engineering

For datasets with high-cardinality categoricals (25+ levels) or messy object
columns, `scripts/engineer_features.py` writes `train_engineered.csv` /
`test_engineered.csv` with numeric coercion of number-like object columns,
missing indicators, and fold-safe m-estimate target encoding. Then rerun
`train_baselines.py` with `--train train_engineered.csv --test
test_engineered.csv`.

Caveat: target-encoded columns make the baseline script's own CV
optimistically biased (its folds differ from the encoding folds). Judge
target-encoded candidates by comparing against raw-feature CV plus at most one
public check — do not trust their CV lift at face value. Plain baselines
already add missing indicators and handle NaN natively, so this script is only
worth running when the profile shows structure it can exploit.

## Selection guidance

- Prefer a model with stable fold AUC to one with a slightly higher mean and high
  variance.
- Consider a blend only when component predictions are meaningfully different.
- Do not submit a file before verifying its schema, finite probabilities, and row
  order against `sample_submission.csv`.
- Record every submitted artifact and submission ID in `experiment_log.md`.
