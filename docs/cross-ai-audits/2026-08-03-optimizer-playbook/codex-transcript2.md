Reading prompt from stdin...
OpenAI Codex v0.145.0
--------
workdir: /tmp/xai_empty
model: gpt-5.6-sol
provider: openai
approval: never
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 019fc964-dd5e-7a43-84e8-29d28cb4359c
--------
user
You are a Kaggle-grandmaster-level tabular ML practitioner. Answer from your own judgement; there
is no predefined answer here and no house position to agree with. Disagreeing with conventional
advice is fine and useful if you can say why.

# The setting

A family of synthetic binary-classification tabular datasets, all from one generating process
family. Per dataset:

- 500 to 50,000 training rows (six of sixteen have under ~1,800 rows).
- 8 to 32 feature columns, mix varies from all-categorical to all-numeric. Categorical
  cardinality ranges from a handful to high.
- Target is balanced (49-51% positive). Missing values present in every dataset, in both
  numeric and categorical columns.
- Exactly 10,000 test rows every time. Metric: ROC AUC.
- Achievable AUC varies a lot across the family: roughly 0.65 to 0.97.

# Hard constraints

- Offline CPU sandbox, no internet, no `pip install`. Available: numpy, pandas, scikit-learn 1.9,
  lightgbm, xgboost, catboost, pyarrow. No GPU. Wall clock for everything: about 50 minutes.
- Total compute per dataset is one machine, a few cores.

# What already exists (so do not propose it again)

A deterministic 5-fold stratified CV portfolio, all preprocessing fitted inside folds:
regularized logistic regression, spline-transformed logistic regression, ExtraTrees, sklearn
HistGradientBoosting, LightGBM, XGBoost, CatBoost (the boosted models fed NaN natively, no
imputation), and an MLP. On top: probability averaging of the CV-best two, rank averaging of
several top subsets, and a greedy forward hill-climb ensemble with replacement fitted on
out-of-fold rank predictions. Roughly 14 candidate prediction files result, each of which can be
submitted and scored.

Two things already measured on these sixteen datasets and found NOT to help: adding
missing-value indicator columns (gradient boosting reads NaN natively already, and the extra
columns hurt the linear and ExtraTrees members), and adding further hyperparameter variants of
model families already in the portfolio (a wide grid netted +0.00001 mean AUC over sixteen
datasets, with several regressions).

# What I want from you

Concrete, testable moves that would raise ROC AUC **beyond** that baseline on this dataset family.
For each one:

1. What exactly to compute or change, specific enough to implement without further design work.
2. Your expected AUC gain, as a number or a range, and on which subset of the family it applies
   (small-n? high-cardinality-categorical? all-numeric?).
3. Implementation cost and runtime risk inside the 50-minute budget.
4. How to verify it is real rather than a cross-validation artifact.

Then two things I care about as much as the ideas themselves:

- **Rank them** by expected gain per unit of implementation cost, and say where you would stop if
  you only had time for three.
- **Say which popular moves you expect to FAIL specifically on synthetic data of this kind**, and
  why. Being wrong in a stated, checkable way is more useful to me than hedging.

Include at least one idea that a competent practitioner would not think of on a first read of this
brief. Be concrete and quantitative; skip generic advice.

2026-08-03T20:50:58.769962Z ERROR rmcp::transport::worker: worker quit with fatal: Transport channel closed, when UnexpectedServerResponse("HTTP 401: {\"error\":\"unauthorized\",\"message\":\"A valid Bearer API key is required.\"}")
codex
I’ll treat this as a portfolio-gap problem: focus on inductive biases the existing tree/linear/neural stack does not already cover, and give gains as deltas against selecting the current best submission per dataset.
codex
The biggest remaining opportunity is not another booster setting. It is adding inductive biases that the current portfolio largely lacks: exact discrete-state lookup, generative evidence aggregation, and smooth distance-based classification.

All gains below mean test-AUC delta versus a locked version of the current best submission recipe. They assume the new candidate is admitted only after honest CV gating. Across all 16 datasets, I would forecast roughly **+0.0015 to +0.004 mean AUC** from the full policy below. I would distrust a claim of +0.01 mean without leakage or a strong generator artifact.

## Ranked by expected gain per implementation cost

| Rank | Move | Best subset | Expected delta when applicable | Runtime per dataset |
|---:|---|---|---:|---:|
| 1 | Exact-row posterior lookup | All/mostly categorical, quantized | +0.003–0.020 | Seconds |
| 2 | Cross-fitted empirical-Bayes evidence model | Small-n, high-cardinality, additive | +0.002–0.012 | <1–4 min |
| 3 | Quantile-scaled RBF SVM | \(n\le3,500\), mostly numeric | +0.004–0.025 | 1–7 min |
| 4 | Gaussian-copula RDA/QDA | Mostly/all numeric | +0.002–0.012 | Seconds |
| 5 | Recover synthetic category semantics | Integer-like categories, ordinal tokens | +0.003–0.030 affected datasets | One booster fit |
| 6 | Per-class Gaussian mixtures | Clustered numeric generators | +0.003–0.015 | 1–6 min |
| 7 | Rotation-augmented boosting | Oblique numeric boundaries | +0.001–0.010 | 5–15 min |
| 8 | Seed bag only the winner | Small-n, unstable top booster | +0.0005–0.003 | 2–3× winner cost |

If I had time for only three, I would implement **#1, #2, and #3**. Number 1 is essentially a free eligibility probe. If its effective match coverage is below 3%, abandon it immediately and use #4 as the third move.

## 1. Exact-row posterior lookup

This is particularly valuable on synthetic all-categorical datasets because the generator may sample from a finite state space. A tree or CatBoost model approximates the conditional probability of a complete tuple; an exact lookup estimates it directly.

For every outer fold:

1. Canonicalize each row as a tuple, with a fixed sentinel for missing values.
2. Use exact equality. Do not fuzzy-round genuinely continuous columns.
3. In the outer-training part, calculate group size \(m\), positive count \(s\), and training prior \(\pi\).
4. For a validation/test row whose complete tuple occurs in training, calculate:

\[
g=\frac{s+5\pi}{m+5}, \qquad
w=\frac{m}{m+10}
\]

5. Blend with the locked baseline probability \(b\):

\[
p=(1-w)b+wg
\]

Unmatched rows retain \(b\). Average fold-specific test predictions as usual.

Define effective coverage as \(\sum_i w_i/n\), not merely the percentage with one match.

- **Expected gain:** +0.001–0.006 at 3–10% effective coverage; +0.003–0.020 above 10%. Occasionally larger if the target is nearly deterministic per tuple.
- **Applies to:** all-categorical, low-cardinality mixed, or heavily quantized numeric data.
- **Cost:** negligible time and perhaps 50–100 lines. Runtime risk is essentially zero.
- **Verification:** construct groups from outer-training rows only. Report total AUC delta and delta separately on matched and unmatched validation rows. Reject it if unmatched-row AUC changes materially; that usually indicates a blending or indexing bug.

A more aggressive follow-up is an “all-but-one-column” lookup for all-categorical data. I would only attempt that after the exact version works, and would require group size at least 10 because it is effectively a high-order target encoding.

## 2. Cross-fitted empirical-Bayes evidence model

Build a generative, per-feature log-likelihood-ratio model. This is not ordinary target encoding: each feature contributes estimated class evidence, and a ridge meta-model learns how much correlated evidence to discount.

For each outer fold:

1. Convert categoricals to levels, pooling levels with training count below  
   `max(3, ceil(0.001*n_train))` into `__RARE__`. Missing is an ordinary level, not an added indicator.
2. Quantile-bin numeric columns using:

   ```text
   B = min(32, max(5, n_train // 100))
   ```

   Learn edges from training only. Missing is a separate bin.
3. For every feature/bin \(b\), use pooled-frequency Dirichlet smoothing:

\[
P(b\mid y)=\frac{n_{b,y}+\alpha q_b}{n_y+\alpha},
\quad
\alpha=\min(100,\max(10,0.01n))
\]

where \(q_b\) is the pooled marginal frequency.
4. The encoded value is:

\[
z_j(x)=\log\frac{P(b_j(x)\mid y=1)}
                    {P(b_j(x)\mid y=0)}
\]

5. Generate these \(z_j\) values for outer-training rows with an inner four-fold cross-fit.
6. Standardize the resulting columns and fit an L2 logistic regression with fixed `C=1`.
7. Refit lookup tables on all outer-training rows, transform the outer validation/test rows, and apply the meta-model.

A worthwhile interaction extension is:

- Consider all pairs whose post-pooling joint cardinality is at most 2,048.
- Using inner OOF encodings, measure log-loss improvement of the joint LLR over the two additive LLRs.
- Estimate a family-wise null using ten label permutations and the maximum improvement across pairs for each permutation.
- Keep at most eight pairs exceeding the 95th percentile of that maximum-null distribution.
- Add their cross-fitted joint LLRs to the ridge model.

This explicitly detects XOR-like or joint categorical effects without spraying hundreds of crosses into a booster.

- **Expected gain:** additive version +0.002–0.012 on small/high-cardinality/additive datasets; typically 0–0.003 on large interaction-heavy data. Selected pair terms can add another +0.003–0.015 when the null test genuinely triggers.
- **Cost:** medium implementation, very low compute. Pandas group-bys may become the bottleneck; integer-code columns and use NumPy counts.
- **Runtime risk:** low, normally under four minutes even with the pair screen.
- **Verification:** all binning, pooling, pair selection, and LLR estimation must occur inside the outer fold. A full-data target-rate table followed by OOF scoring is invalid, even if the final ridge model is cross-fitted.

## 3. RBF SVM on the small numeric datasets

The portfolio lacks a smooth local kernel. RBF SVMs remain unusually competitive on small synthetic numeric problems, particularly where the decision surface is curved but not well represented by axis-aligned partitions.

Eligibility:

```text
n_train <= 3500
numeric columns >= 60% of columns
post-encoding dimension <= 500
```

Pipeline inside every fold:

- Numeric: median imputation, then `QuantileTransformer(output_distribution="normal", n_quantiles=min(256, n_train))`.
- Categorical: missing sentinel and `OneHotEncoder` with rare pooling at `max(3, ceil(0.002*n_train))`.
- `SVC(kernel="rbf", probability=False, cache_size=4096)`.

Use the following four configurations, selected by three-fold inner CV inside each outer fold:

```text
(C, gamma) =
(1,   0.3 / d_eff)
(3,   1.0 / d_eff)
(10,  1.0 / d_eff)
(10,  3.0 / d_eff)
```

Use `d_eff = n_numeric + 2*n_original_categorical`, rather than the one-hot width. Do not enable probability estimation; it adds substantial cost and cannot improve standalone AUC.

For averaging fold predictions, percentile-rank each fold’s test decision function before averaging. This avoids arbitrary decision-function scale differences across folds.

- **Expected gain:** +0.004–0.025 on eligible smooth numeric problems; occasionally +0.03 or more below 1,800 rows. Little value on high-cardinality categorical data.
- **Cost:** low engineering cost. Approximately 1–4 minutes for the six very small datasets, potentially 5–7 minutes near the 3,500-row cutoff.
- **Runtime risk:** superlinear scaling. Enforce the row and encoded-width caps rigidly.
- **Verification:** nested configuration selection is important here—the best RBF width on the same five OOF folds is a classic winner’s-curse source. Require the improvement to be positive under at least two additional fold partitions.

## 4. Gaussian-copula RDA/QDA

This is an extremely cheap probe for Gaussian or approximately elliptical synthetic structure.

For datasets with at least 80% numeric columns:

1. Apply the same fold-fitted normal quantile transform.
2. Replace remaining transformed NaNs with zero, the transformed marginal center. Do not add indicators.
3. Fit:

   - `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`
   - `QuadraticDiscriminantAnalysis(reg_param=r)` for \(r\in\{0.5,0.8,0.95\}\)

4. Select among the four using an inner three-fold CV.
5. Test both standalone and as a predeclared 25% rank addition to the current ensemble.

QDA introduces quadratic covariance structure that neither spline logistic nor axis-aligned boosting represents efficiently.

- **Expected gain:** +0.002–0.012 on correlated, roughly Gaussian numeric problems; occasionally +0.02. Essentially zero on categorical or highly multimodal problems.
- **Cost:** tiny, normally seconds.
- **Risk:** covariance warnings or singularity on very small data; the heavy regularization values are intentional.
- **Verification:** improvement should survive different outer splits. A one-split QDA win on \(n=500\) is not credible.

## 5. Recover semantics accidentally preserved in synthetic categories

This is the move many competent practitioners would miss: synthetic generators often stringify bins or category IDs without destroying their latent order.

Add label-free duplicate representations:

- For a numeric column with at most `max(20, 0.01*n)` unique values, retain the numeric version and duplicate it as categorical.
- For every categorical column, add `log1p(training_count)` and training frequency.
- Parse a numeric token only when at least 90% of nonmissing levels match a common-prefix pattern such as `segment_17`, and the token is unique for at least 90% of levels.
- Add the parsed token as numeric, plus `log1p(token)` when nonnegative.
- Retain the original unordered categorical column.

Feed the augmented data to one existing CatBoost or LightGBM configuration; do not start another parameter search.

Do not use arbitrary lexicographic category codes. `category_2 < category_11` is only meaningful because the numeric token was explicitly recovered.

- **Expected gain:** +0.003–0.030 on affected datasets, usually zero elsewhere. Count features alone are more likely to produce only 0–0.002 because CatBoost already captures some of that information.
- **Cost:** low implementation; runtime is one additional boosted candidate, commonly 3–12 minutes.
- **Verification:** feature eligibility must be decided syntactically, without looking at the target. Ablate token, count, and low-cardinality duplication separately on a second fold partition.

## 6. Per-class mixture discriminant

For numeric datasets that appear clustered or multimodal, fit a density model per class:

- Median-impute and standardize inside the fold.
- For each class separately fit `GaussianMixture` with:

  ```text
  n_components in {1, 2, 4, 8}
  covariance_type="diag"
  reg_covar=0.05
  n_init=2
  max_iter=100
  ```

- Select component count through inner three-fold AUC.
- Score using `log p(x|y=1) - log p(x|y=0)`.

This is particularly well matched to generators that form classes from several noisy cluster centers.

- **Expected gain:** +0.003–0.015 on multimodal numeric data, occasionally larger; negative on arbitrary marginally transformed real-data-like generators.
- **Cost:** 1–6 minutes.
- **Risk:** convergence and poor geometry when missingness is heavy or variables are strongly non-Gaussian.
- **Verification:** compare against the one-component version. If only one particular component count wins on one split, it is probably selection noise.

## 7. Rotation-augmented boosting

Every current tree model is fundamentally axis-aligned. Add several deterministic rotated coordinate systems without removing the originals.

Inside each fold:

1. Median-impute and standardize numeric columns solely for constructing projections.
2. Generate three orthogonal matrices by QR decomposition of seeded Gaussian matrices, using fixed seeds such as 17, 29, and 43.
3. Append all three \(ZQ_s\) matrices and the fold-fitted PCA scores to the original columns.
4. Train one existing HistGradientBoosting or LightGBM configuration on original plus projected features.

With 32 numeric columns this adds at most 128 columns, which is still manageable.

- **Expected gain:** +0.001–0.010 when boundaries are oblique; occasional +0.015. Usually no gain on clearly axis-aligned or mostly categorical data.
- **Cost:** simple implementation but 2–4× the feature-search work of the underlying booster; roughly 5–15 minutes.
- **Runtime risk:** medium.
- **Verification:** repeat with a second predeclared set of rotation seeds and average them. Do not select the luckiest rotation set from OOF AUC.

## 8. Seed bagging only the locked winner

This is variance reduction, not another hyperparameter variant.

Using the same folds and parameters, retrain only the leading stochastic CatBoost/LightGBM/XGBoost candidate with seeds 13, 113, 213, and 313. Average raw probabilities within each fold before ranking or ensembling.

- **Expected gain:** +0.0005–0.003, concentrated below 1,800 rows. Negligible on 50,000-row data.
- **Cost:** two to three additional copies of the most expensive model.
- **Runtime risk:** high relative to its gain.
- **Verification:** record AUC after 1, 2, and 4 seeds. A real variance-reduction effect should improve or plateau smoothly; a jump from one particular seed is not evidence.

## Verification protocol I would use

Lock the current baseline before examining any new OOF results. Otherwise “baseline selection plus new-candidate selection” becomes an expanding multiple-comparisons exercise.

For each new move:

1. Use the existing five folds as the first screen.
2. For \(n<1,800\), confirm shortlisted moves on three independent five-fold partitions. For larger data, two partitions are sufficient for screening.
3. Any target-dependent transform or feature selection must be nested inside the outer fold.
4. Compare paired OOF predictions. Use a 2,000-replicate stratified paired bootstrap for evaluation uncertainty, but treat fold-partition variation as the primary measure of training uncertainty.
5. Test the candidate standalone and with one predeclared 25% rank blend. Optimize other blend weights only inside a nested meta-CV.
6. For small datasets, require:

   - mean delta at least +0.0015,
   - positive repeat-level delta on at least two of three partitions,
   - no repeat worse than −0.002.

7. At the family level, reserve at least four of the sixteen datasets as untouched confirmation datasets. Repeated CV on the same sixteen cannot prove that a hand-built routing policy generalizes to the family.

## Popular moves I expect to fail here

These are checkable predictions, not merely cautions:

- **Pseudo-labeling:** median delta at or below zero, losing on at least half the datasets. Train and test are already IID; unlabeled test rows add almost no information about \(P(y\mid x)\), and confident mistakes get reinforced.

- **SMOTE, oversampling, or class weighting:** median loss around 0.001–0.004 on the small datasets. The target is balanced, and interpolation between synthetic minority points can cross genuine class geometry.

- **Probability calibration as a standalone improvement:** exactly zero AUC change when the calibrator is strictly monotone. It can only affect probability-scale blends, which rank averaging already largely neutralizes.

- **Blind degree-two polynomial expansion:** mean delta no better than zero and small-n losses of 0.002–0.010. With 32 columns it creates hundreds of noisy terms, while the existing MLP and boosted models already cover the easy interactions.

- **Arbitrary ordinal encoding of categories:** negative on average. A numeric suffix is useful only when the string construction provides evidence of preserved order; pandas category codes do not.

- **Replacing features with PCA components:** negative on average. High marginal variance is not the same as discriminative variance. Appending rotations is testable; replacing originals throws away useful axis-aligned structure.

- **Adversarial validation followed by feature removal or importance weighting:** no systematic gain. With IID synthetic train/test generation, an adversarial classifier primarily finds finite-sample fluctuations, especially because the test set is always 10,000 rows while training size varies.

- **Unconstrained stacking on the existing 14 OOF files:** likely to improve OOF and hurt test on the six smallest datasets. Those files are highly correlated, so the apparent number of weight choices is much larger than the effective information available.

- **Full-data target encoding followed by “OOF” model fitting:** spectacular apparent CV gains and no corresponding test gain. The encoding itself must be cross-fitted; cross-fitting only the downstream model does not repair leakage.

- **More generic hyperparameter optimization:** I expect another near-zero family mean, consistent with the measured +0.00001. The portfolio’s remaining error is mainly inductive-bias and selection variance, not failure to locate a slightly better learning rate.
tokens used
30,476
The biggest remaining opportunity is not another booster setting. It is adding inductive biases that the current portfolio largely lacks: exact discrete-state lookup, generative evidence aggregation, and smooth distance-based classification.

All gains below mean test-AUC delta versus a locked version of the current best submission recipe. They assume the new candidate is admitted only after honest CV gating. Across all 16 datasets, I would forecast roughly **+0.0015 to +0.004 mean AUC** from the full policy below. I would distrust a claim of +0.01 mean without leakage or a strong generator artifact.

## Ranked by expected gain per implementation cost

| Rank | Move | Best subset | Expected delta when applicable | Runtime per dataset |
|---:|---|---|---:|---:|
| 1 | Exact-row posterior lookup | All/mostly categorical, quantized | +0.003–0.020 | Seconds |
| 2 | Cross-fitted empirical-Bayes evidence model | Small-n, high-cardinality, additive | +0.002–0.012 | <1–4 min |
| 3 | Quantile-scaled RBF SVM | \(n\le3,500\), mostly numeric | +0.004–0.025 | 1–7 min |
| 4 | Gaussian-copula RDA/QDA | Mostly/all numeric | +0.002–0.012 | Seconds |
| 5 | Recover synthetic category semantics | Integer-like categories, ordinal tokens | +0.003–0.030 affected datasets | One booster fit |
| 6 | Per-class Gaussian mixtures | Clustered numeric generators | +0.003–0.015 | 1–6 min |
| 7 | Rotation-augmented boosting | Oblique numeric boundaries | +0.001–0.010 | 5–15 min |
| 8 | Seed bag only the winner | Small-n, unstable top booster | +0.0005–0.003 | 2–3× winner cost |

If I had time for only three, I would implement **#1, #2, and #3**. Number 1 is essentially a free eligibility probe. If its effective match coverage is below 3%, abandon it immediately and use #4 as the third move.

## 1. Exact-row posterior lookup

This is particularly valuable on synthetic all-categorical datasets because the generator may sample from a finite state space. A tree or CatBoost model approximates the conditional probability of a complete tuple; an exact lookup estimates it directly.

For every outer fold:

1. Canonicalize each row as a tuple, with a fixed sentinel for missing values.
2. Use exact equality. Do not fuzzy-round genuinely continuous columns.
3. In the outer-training part, calculate group size \(m\), positive count \(s\), and training prior \(\pi\).
4. For a validation/test row whose complete tuple occurs in training, calculate:

\[
g=\frac{s+5\pi}{m+5}, \qquad
w=\frac{m}{m+10}
\]

5. Blend with the locked baseline probability \(b\):

\[
p=(1-w)b+wg
\]

Unmatched rows retain \(b\). Average fold-specific test predictions as usual.

Define effective coverage as \(\sum_i w_i/n\), not merely the percentage with one match.

- **Expected gain:** +0.001–0.006 at 3–10% effective coverage; +0.003–0.020 above 10%. Occasionally larger if the target is nearly deterministic per tuple.
- **Applies to:** all-categorical, low-cardinality mixed, or heavily quantized numeric data.
- **Cost:** negligible time and perhaps 50–100 lines. Runtime risk is essentially zero.
- **Verification:** construct groups from outer-training rows only. Report total AUC delta and delta separately on matched and unmatched validation rows. Reject it if unmatched-row AUC changes materially; that usually indicates a blending or indexing bug.

A more aggressive follow-up is an “all-but-one-column” lookup for all-categorical data. I would only attempt that after the exact version works, and would require group size at least 10 because it is effectively a high-order target encoding.

## 2. Cross-fitted empirical-Bayes evidence model

Build a generative, per-feature log-likelihood-ratio model. This is not ordinary target encoding: each feature contributes estimated class evidence, and a ridge meta-model learns how much correlated evidence to discount.

For each outer fold:

1. Convert categoricals to levels, pooling levels with training count below  
   `max(3, ceil(0.001*n_train))` into `__RARE__`. Missing is an ordinary level, not an added indicator.
2. Quantile-bin numeric columns using:

   ```text
   B = min(32, max(5, n_train // 100))
   ```

   Learn edges from training only. Missing is a separate bin.
3. For every feature/bin \(b\), use pooled-frequency Dirichlet smoothing:

\[
P(b\mid y)=\frac{n_{b,y}+\alpha q_b}{n_y+\alpha},
\quad
\alpha=\min(100,\max(10,0.01n))
\]

where \(q_b\) is the pooled marginal frequency.
4. The encoded value is:

\[
z_j(x)=\log\frac{P(b_j(x)\mid y=1)}
                    {P(b_j(x)\mid y=0)}
\]

5. Generate these \(z_j\) values for outer-training rows with an inner four-fold cross-fit.
6. Standardize the resulting columns and fit an L2 logistic regression with fixed `C=1`.
7. Refit lookup tables on all outer-training rows, transform the outer validation/test rows, and apply the meta-model.

A worthwhile interaction extension is:

- Consider all pairs whose post-pooling joint cardinality is at most 2,048.
- Using inner OOF encodings, measure log-loss improvement of the joint LLR over the two additive LLRs.
- Estimate a family-wise null using ten label permutations and the maximum improvement across pairs for each permutation.
- Keep at most eight pairs exceeding the 95th percentile of that maximum-null distribution.
- Add their cross-fitted joint LLRs to the ridge model.

This explicitly detects XOR-like or joint categorical effects without spraying hundreds of crosses into a booster.

- **Expected gain:** additive version +0.002–0.012 on small/high-cardinality/additive datasets; typically 0–0.003 on large interaction-heavy data. Selected pair terms can add another +0.003–0.015 when the null test genuinely triggers.
- **Cost:** medium implementation, very low compute. Pandas group-bys may become the bottleneck; integer-code columns and use NumPy counts.
- **Runtime risk:** low, normally under four minutes even with the pair screen.
- **Verification:** all binning, pooling, pair selection, and LLR estimation must occur inside the outer fold. A full-data target-rate table followed by OOF scoring is invalid, even if the final ridge model is cross-fitted.

## 3. RBF SVM on the small numeric datasets

The portfolio lacks a smooth local kernel. RBF SVMs remain unusually competitive on small synthetic numeric problems, particularly where the decision surface is curved but not well represented by axis-aligned partitions.

Eligibility:

```text
n_train <= 3500
numeric columns >= 60% of columns
post-encoding dimension <= 500
```

Pipeline inside every fold:

- Numeric: median imputation, then `QuantileTransformer(output_distribution="normal", n_quantiles=min(256, n_train))`.
- Categorical: missing sentinel and `OneHotEncoder` with rare pooling at `max(3, ceil(0.002*n_train))`.
- `SVC(kernel="rbf", probability=False, cache_size=4096)`.

Use the following four configurations, selected by three-fold inner CV inside each outer fold:

```text
(C, gamma) =
(1,   0.3 / d_eff)
(3,   1.0 / d_eff)
(10,  1.0 / d_eff)
(10,  3.0 / d_eff)
```

Use `d_eff = n_numeric + 2*n_original_categorical`, rather than the one-hot width. Do not enable probability estimation; it adds substantial cost and cannot improve standalone AUC.

For averaging fold predictions, percentile-rank each fold’s test decision function before averaging. This avoids arbitrary decision-function scale differences across folds.

- **Expected gain:** +0.004–0.025 on eligible smooth numeric problems; occasionally +0.03 or more below 1,800 rows. Little value on high-cardinality categorical data.
- **Cost:** low engineering cost. Approximately 1–4 minutes for the six very small datasets, potentially 5–7 minutes near the 3,500-row cutoff.
- **Runtime risk:** superlinear scaling. Enforce the row and encoded-width caps rigidly.
- **Verification:** nested configuration selection is important here—the best RBF width on the same five OOF folds is a classic winner’s-curse source. Require the improvement to be positive under at least two additional fold partitions.

## 4. Gaussian-copula RDA/QDA

This is an extremely cheap probe for Gaussian or approximately elliptical synthetic structure.

For datasets with at least 80% numeric columns:

1. Apply the same fold-fitted normal quantile transform.
2. Replace remaining transformed NaNs with zero, the transformed marginal center. Do not add indicators.
3. Fit:

   - `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`
   - `QuadraticDiscriminantAnalysis(reg_param=r)` for \(r\in\{0.5,0.8,0.95\}\)

4. Select among the four using an inner three-fold CV.
5. Test both standalone and as a predeclared 25% rank addition to the current ensemble.

QDA introduces quadratic covariance structure that neither spline logistic nor axis-aligned boosting represents efficiently.

- **Expected gain:** +0.002–0.012 on correlated, roughly Gaussian numeric problems; occasionally +0.02. Essentially zero on categorical or highly multimodal problems.
- **Cost:** tiny, normally seconds.
- **Risk:** covariance warnings or singularity on very small data; the heavy regularization values are intentional.
- **Verification:** improvement should survive different outer splits. A one-split QDA win on \(n=500\) is not credible.

## 5. Recover semantics accidentally preserved in synthetic categories

This is the move many competent practitioners would miss: synthetic generators often stringify bins or category IDs without destroying their latent order.

Add label-free duplicate representations:

- For a numeric column with at most `max(20, 0.01*n)` unique values, retain the numeric version and duplicate it as categorical.
- For every categorical column, add `log1p(training_count)` and training frequency.
- Parse a numeric token only when at least 90% of nonmissing levels match a common-prefix pattern such as `segment_17`, and the token is unique for at least 90% of levels.
- Add the parsed token as numeric, plus `log1p(token)` when nonnegative.
- Retain the original unordered categorical column.

Feed the augmented data to one existing CatBoost or LightGBM configuration; do not start another parameter search.

Do not use arbitrary lexicographic category codes. `category_2 < category_11` is only meaningful because the numeric token was explicitly recovered.

- **Expected gain:** +0.003–0.030 on affected datasets, usually zero elsewhere. Count features alone are more likely to produce only 0–0.002 because CatBoost already captures some of that information.
- **Cost:** low implementation; runtime is one additional boosted candidate, commonly 3–12 minutes.
- **Verification:** feature eligibility must be decided syntactically, without looking at the target. Ablate token, count, and low-cardinality duplication separately on a second fold partition.

## 6. Per-class mixture discriminant

For numeric datasets that appear clustered or multimodal, fit a density model per class:

- Median-impute and standardize inside the fold.
- For each class separately fit `GaussianMixture` with:

  ```text
  n_components in {1, 2, 4, 8}
  covariance_type="diag"
  reg_covar=0.05
  n_init=2
  max_iter=100
  ```

- Select component count through inner three-fold AUC.
- Score using `log p(x|y=1) - log p(x|y=0)`.

This is particularly well matched to generators that form classes from several noisy cluster centers.

- **Expected gain:** +0.003–0.015 on multimodal numeric data, occasionally larger; negative on arbitrary marginally transformed real-data-like generators.
- **Cost:** 1–6 minutes.
- **Risk:** convergence and poor geometry when missingness is heavy or variables are strongly non-Gaussian.
- **Verification:** compare against the one-component version. If only one particular component count wins on one split, it is probably selection noise.

## 7. Rotation-augmented boosting

Every current tree model is fundamentally axis-aligned. Add several deterministic rotated coordinate systems without removing the originals.

Inside each fold:

1. Median-impute and standardize numeric columns solely for constructing projections.
2. Generate three orthogonal matrices by QR decomposition of seeded Gaussian matrices, using fixed seeds such as 17, 29, and 43.
3. Append all three \(ZQ_s\) matrices and the fold-fitted PCA scores to the original columns.
4. Train one existing HistGradientBoosting or LightGBM configuration on original plus projected features.

With 32 numeric columns this adds at most 128 columns, which is still manageable.

- **Expected gain:** +0.001–0.010 when boundaries are oblique; occasional +0.015. Usually no gain on clearly axis-aligned or mostly categorical data.
- **Cost:** simple implementation but 2–4× the feature-search work of the underlying booster; roughly 5–15 minutes.
- **Runtime risk:** medium.
- **Verification:** repeat with a second predeclared set of rotation seeds and average them. Do not select the luckiest rotation set from OOF AUC.

## 8. Seed bagging only the locked winner

This is variance reduction, not another hyperparameter variant.

Using the same folds and parameters, retrain only the leading stochastic CatBoost/LightGBM/XGBoost candidate with seeds 13, 113, 213, and 313. Average raw probabilities within each fold before ranking or ensembling.

- **Expected gain:** +0.0005–0.003, concentrated below 1,800 rows. Negligible on 50,000-row data.
- **Cost:** two to three additional copies of the most expensive model.
- **Runtime risk:** high relative to its gain.
- **Verification:** record AUC after 1, 2, and 4 seeds. A real variance-reduction effect should improve or plateau smoothly; a jump from one particular seed is not evidence.

## Verification protocol I would use

Lock the current baseline before examining any new OOF results. Otherwise “baseline selection plus new-candidate selection” becomes an expanding multiple-comparisons exercise.

For each new move:

1. Use the existing five folds as the first screen.
2. For \(n<1,800\), confirm shortlisted moves on three independent five-fold partitions. For larger data, two partitions are sufficient for screening.
3. Any target-dependent transform or feature selection must be nested inside the outer fold.
4. Compare paired OOF predictions. Use a 2,000-replicate stratified paired bootstrap for evaluation uncertainty, but treat fold-partition variation as the primary measure of training uncertainty.
5. Test the candidate standalone and with one predeclared 25% rank blend. Optimize other blend weights only inside a nested meta-CV.
6. For small datasets, require:

   - mean delta at least +0.0015,
   - positive repeat-level delta on at least two of three partitions,
   - no repeat worse than −0.002.

7. At the family level, reserve at least four of the sixteen datasets as untouched confirmation datasets. Repeated CV on the same sixteen cannot prove that a hand-built routing policy generalizes to the family.

## Popular moves I expect to fail here

These are checkable predictions, not merely cautions:

- **Pseudo-labeling:** median delta at or below zero, losing on at least half the datasets. Train and test are already IID; unlabeled test rows add almost no information about \(P(y\mid x)\), and confident mistakes get reinforced.

- **SMOTE, oversampling, or class weighting:** median loss around 0.001–0.004 on the small datasets. The target is balanced, and interpolation between synthetic minority points can cross genuine class geometry.

- **Probability calibration as a standalone improvement:** exactly zero AUC change when the calibrator is strictly monotone. It can only affect probability-scale blends, which rank averaging already largely neutralizes.

- **Blind degree-two polynomial expansion:** mean delta no better than zero and small-n losses of 0.002–0.010. With 32 columns it creates hundreds of noisy terms, while the existing MLP and boosted models already cover the easy interactions.

- **Arbitrary ordinal encoding of categories:** negative on average. A numeric suffix is useful only when the string construction provides evidence of preserved order; pandas category codes do not.

- **Replacing features with PCA components:** negative on average. High marginal variance is not the same as discriminative variance. Appending rotations is testable; replacing originals throws away useful axis-aligned structure.

- **Adversarial validation followed by feature removal or importance weighting:** no systematic gain. With IID synthetic train/test generation, an adversarial classifier primarily finds finite-sample fluctuations, especially because the test set is always 10,000 rows while training size varies.

- **Unconstrained stacking on the existing 14 OOF files:** likely to improve OOF and hurt test on the six smallest datasets. Those files are highly correlated, so the apparent number of weight choices is much larger than the effective information available.

- **Full-data target encoding followed by “OOF” model fitting:** spectacular apparent CV gains and no corresponding test gain. The encoding itself must be cross-fitted; cross-fitting only the downstream model does not repair leakage.

- **More generic hyperparameter optimization:** I expect another near-zero family mean, consistent with the measured +0.00001. The portfolio’s remaining error is mainly inductive-bias and selection variance, not failure to locate a slightly better learning rate.
