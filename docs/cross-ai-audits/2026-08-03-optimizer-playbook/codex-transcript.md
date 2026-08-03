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
session id: 019fc961-cf28-7dd3-8b5f-070496ab676d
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

2026-08-03T20:47:38.870204Z ERROR rmcp::transport::worker: worker quit with fatal: Transport channel closed, when UnexpectedServerResponse("HTTP 401: {\"error\":\"unauthorized\",\"message\":\"A valid Bearer API key is required.\"}")
codex
The portfolio is already saturated on model families. I would spend the remaining budget on representations that expose synthetic structure, plus fixing ensemble-selection overfit. All gains below are absolute AUC and incremental to the best existing candidate; they are not additive.

## 1. Cross-fit the ensemble selection itself

The current greedy hill climb is optimized and evaluated on the same OOF predictions. With 14 correlated candidates, this can easily manufacture 0.001–0.004 of apparent OOF gain.

Compute:

1. Rank-transform each candidate’s OOF predictions separately inside its validation fold. Rank-transform each test prediction vector globally.
2. For meta-fold \(k\), use the other four folds to build a nonnegative rank ensemble:
   - Start with the best single candidate.
   - At each step, add one candidate with weight from `{0.05, 0.10, 0.20, 0.35, 0.50}`.
   - Optimize concatenated AUC on the four training folds.
   - Cap the ensemble at four distinct candidates; no replacement.
   - Require at least 0.0005 training-fold improvement to add a member.
3. Apply those weights to held-out fold \(k\) and to test.
4. Concatenate the five held-out predictions for honest meta-OOF. Average the five weighted test predictions.
5. Keep this candidate only if it improves honest meta-OOF and is positive on at least four of five folds.

Expected gain: +0.0005 to +0.0020 across the family, concentrated in small-\(n\) datasets and datasets where several boosters are essentially tied. It may show no gain where one model clearly dominates.

Cost: under a minute, small implementation effort, negligible runtime risk.

Verification: compare the honest meta-OOF prediction—not the OOF score used to learn weights—to the existing top-two and rank-average candidates. Across the 16 datasets, require a positive median delta and at least 10/16 wins. If this procedure selects a simple two-model average, believe it; the original hill climb was probably overfitting.

## 2. Build an empirical-Bayes evidence model, including hierarchical pair effects

This is materially different from ordinary one-hot logistic regression and from CatBoost CTRs.

For each outer training fold:

- Numeric columns:
  - Use 16 quantile bins for \(n<2{,}000\), otherwise 32.
  - Missing is one bin, not an additional indicator.
- Categorical columns:
  - Pool levels occurring fewer than three times into a rare level.
  - Encode each level using smoothed log evidence:

\[
w_c=\operatorname{logit}\left(\frac{s_c+20\mu}{n_c+20}\right)-\operatorname{logit}(\mu)
\]

where \(s_c\) is the positive count, \(n_c\) the level count, and \(\mu\) the fold prior.

Construct these encodings using an inner four-fold cross-fit. For outer validation and test, average mappings from the four inner training partitions so training and inference have similar support.

Then consider categorical×categorical and categorical×binned-numeric pairs. Keep a pair only when:

- At least 70% of rows belong to pair levels seen at least twice.
- The number of distinct pair levels is below \(n/2\).
- Its inner-OOF binned/log-evidence score beats both constituent features by at least 0.002 AUC.
- Keep at most 24 pairs.

Use hierarchical shrinkage for pairs. If \(q_{ab}\) is the probability implied by the two single-feature evidence terms:

\[
\tilde p_{ab}=\frac{s_{ab}+20q_{ab}}{n_{ab}+20}
\]

Encode only the residual pair evidence, \(\operatorname{logit}(\tilde p_{ab})-\operatorname{logit}(q_{ab})\).

Fit a strongly regularized logistic regression on the single and residual-pair evidence features. Generate its own prediction and a rank blend with the current best model.

Expected gain:

- +0.001 to +0.006 on small-\(n\), high-cardinality categorical datasets.
- +0.003 to +0.015 when the generator contains a few genuine pairwise categorical rules.
- Roughly 0 to +0.001 on smooth, large numeric datasets.

Cost: moderate implementation; approximately 2–6 minutes per dataset. The main risk is accidentally leaking pair selection or encodings across folds.

Verification: pair selection, rare-level pooling, bin boundaries, and evidence mappings must all occur inside the outer training fold. Require pair effects to have the same sign of improvement in at least three inner folds. A global target encoding before CV will produce very convincing fiction here.

## 3. Search a small algebraic feature grammar

Axis-aligned trees approximate diagonal, multiplicative, and radial boundaries inefficiently. Synthetic generators use those boundaries much more often than natural business data does.

For robust-scaled numeric features \(u_i\), stream the following candidates without materializing all of them:

- Unary: `abs(u_i)`, `u_i**2`
- For each \(i<j\):
  - `u_i + u_j`
  - `u_i - u_j`
  - `u_i * u_j`
  - `abs(u_i - u_j)`
  - `u_i / (1 + abs(u_j))`
  - `u_j / (1 + abs(u_i))`

Let missing values propagate as NaN.

Inside each outer training fold, split the training portion into two stratified halves. Score each candidate using a 32-bin evidence predictor trained on one half and evaluated on the other, then reverse the halves. Retain at most 32 candidates that:

- Improve over the better parent feature by at least 0.003 mean AUC.
- Improve in both directions.
- Are not more than 0.98 Spearman-correlated with an already selected transform.

For \(n<1{,}800\), tighten the threshold to 0.01 and cap at 12 transforms. Feed the selected transforms to one existing LightGBM configuration; do not reopen hyperparameter tuning.

Expected gain:

- +0.002 to +0.012 on numeric datasets with diagonal, product, ratio, XOR-like, or distance-based signal.
- Occasionally +0.02 if a generator expression is recovered almost exactly.
- Essentially zero on additive or categorical datasets.
- Family-wide expectation: about +0.0007 to +0.0025.

Cost: moderate implementation, 5–15 minutes at 50,000×32 if candidates are scored in chunks. Materializing thousands of columns is the main runtime/memory failure mode.

Verification: transform screening must be inside every outer fold. Inspect whether the same algebraic forms and feature pairs recur across folds. A transform selected in only one fold is probably noise.

## 4. Add a Gaussian-copula discriminant model

This is a cheap source of decision geometry absent from the portfolio.

For numeric datasets:

1. Fit a fold-local `QuantileTransformer(output_distribution="normal")`, using at most 1,000 quantiles.
2. Map missing numeric values to zero after transformation.
3. Fit:
   - `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`
   - `QuadraticDiscriminantAnalysis(reg_param=0.5)` when \(n/p \ge 30\)
4. Rank-average LDA and QDA only if QDA improves at least three folds; otherwise use LDA.
5. Test a 20–30% rank blend with the best existing model.

Expected gain: +0.001 to +0.008 on correlated Gaussian-copula, elliptical, or quadratic all-numeric problems. Family-wide expectation is only +0.0003 to +0.001 because logistic regression already covers the easy linear cases.

Cost: low; seconds to about a minute. QDA instability is the only serious risk.

Verification: look for consistent improvement specifically where QDA and the tree models make weakly correlated errors. Reject immediately if covariance warnings or fold-to-fold AUC swings exceed about 0.02.

## 5. Use the 10,000 test rows to estimate unlabeled generator coordinates

This is the less-obvious synthetic-data bet.

For high-cardinality categorical columns, compute from training plus unlabeled test:

- `log1p(population_count(category))`
- Population-frequency percentile rank
- A parsed numeric value when at least 80% of nonmissing tokens contain a consistent integer or floating-point component

Feed these as additional numeric features to the evidence model. This can recover a latent coordinate when synthetic categories are generated from ordered bins, numbered states, or a frequency-ranked distribution. It also provides usable information for categories rare or absent in a 500-row training set.

To simulate this honestly during CV, population counts for an outer validation fold must use outer-training \(X\) plus validation \(X\), but never validation \(y\). That mirrors using train plus test covariates.

Also hash the complete row for all-categorical or low-cardinality datasets. If at least 2% of OOF rows have an exact training match, create an exact-match posterior using smoothing strength 2 and blend it through the honest ensemble procedure.

Expected gain:

- Usually zero.
- +0.002 to +0.015 on small-\(n\), high-cardinality data when category names or population frequencies encode latent order.
- +0.005 to +0.05 if exact discrete rows recur and their labels are highly consistent.

Cost: low, around 1–3 minutes. Runtime risk is negligible; false discovery risk is high.

Verification: parsed order or frequency effects must be stable across folds and across category levels, not driven by two extreme categories. For duplicate matching, report both OOF match coverage and test match coverage; good OOF performance with negligible test coverage is useless.

## 6. Blend a full-data booster with the fold bag on the six tiny datasets

The five test models underlying a CV prediction each see only 80% of the labels. That matters at \(n=500\) much more than at \(n=50{,}000\).

For the CV-best booster:

- Take the median fold `best_iteration`.
- Fit one model on 100% of training data using that iteration count.
- Rank-blend 50% full-data prediction and 50% existing five-fold prediction.

Before deploying, run a cheap learning-curve check: on each existing outer fold, compare the normal 80%-trained model against the same model trained on only 60%. Proceed only if 80% wins at least four folds.

Expected gain: +0.001 to +0.004 for some sub-1,800-row datasets; approximately zero for large datasets. It can hurt very noisy tiny datasets because the fold bag has lower variance.

Cost: one additional final fit plus five reduced-data checks; normally under 3 minutes on the small datasets.

Verification: the learning-curve condition is essential. Do not select the blend weight directly on predictions from a full model containing the validation observations.

## Ranking and cutoff

My ranking by expected gain per engineering cost is:

1. Cross-fitted ensemble selection
2. Empirical-Bayes evidence model with hierarchical pairs
3. Screened algebraic feature grammar
4. Gaussian-copula LDA/QDA
5. Unlabeled generator-coordinate and duplicate audit
6. Full-data/fold-bag blending

If I could implement only three, I would stop after the first three. They address three distinct remaining failure modes: ensemble overfit, discrete conditional structure, and non-axis-aligned numeric structure. I would still perform the exact-duplicate check during data loading because it is a few lines and can expose a rare, enormous opportunity.

## Verification across the family

The real unit of validation is the dataset, not the row.

- Freeze all thresholds and routing rules after using at most eight development datasets.
- Apply the unchanged recipe to the other eight.
- Report per-dataset AUC deltas, median delta, number of wins, and worst regression.
- For individual datasets, use a paired, class-stratified bootstrap of the two OOF prediction vectors. Repeat the five-fold split with three seeds only for finalists, especially below 1,800 rows.
- Treat improvements below 0.001 on one dataset as unresolved unless they repeat across datasets. A 10,000-row test set still has enough AUC sampling noise to make leaderboard differences of that size unpersuasive.

## Popular moves I expect to fail

- Pseudo-labeling: expected median effect −0.001 to −0.005. IID unlabeled test rows add no conditional information, and boosted-tree confidence is too optimistic. Even the 0.97-AUC cases usually reinforce boundary errors.
- SMOTE, class weighting, balanced subsampling, or focal loss: the target is already balanced. These change the effective objective away from the desired ranking problem and normally add variance.
- Probability calibration or threshold tuning: monotone calibration changes ROC AUC by exactly zero apart from ties; nonmonotone calibration can only make ranking worse.
- Global target encoding followed by CV: it will appear spectacular on the small/high-cardinality datasets and fail on test. Leakage through category statistics is often worth a fake +0.01 or more.
- Generic degree-two polynomial expansion: unlike the screened grammar, this adds hundreds of weak products simultaneously. Regularization does not fully rescue it at \(n=500\), and missingness makes the representation worse.
- PCA, autoencoders, or variance-based feature selection: synthetic signal is frequently low-variance or interaction-only. Unsupervised reconstruction quality has little relationship to AUC.
- Adversarial train/test reweighting: these datasets are likely IID. A discriminator above 0.5 will mostly learn rare-category sampling noise, especially with only hundreds of training rows.
- More seeds or more near-identical boosted models: perhaps +0.0001 to +0.0004 from variance reduction, but poor return under a 50-minute CPU limit. The existing hyperparameter-grid result is strong evidence that this avenue is exhausted.
- Blind ordinal encoding of arbitrary categories: trees invent meaningless adjacency. Only use order when token parsing or population-frequency behavior demonstrates a stable generator coordinate.
- Adding weaker models to an ensemble for “diversity”: error diversity is useful only when the candidate has conditional signal. A weak, decorrelated model usually just dilutes the ranking.
tokens used
23,670
The portfolio is already saturated on model families. I would spend the remaining budget on representations that expose synthetic structure, plus fixing ensemble-selection overfit. All gains below are absolute AUC and incremental to the best existing candidate; they are not additive.

## 1. Cross-fit the ensemble selection itself

The current greedy hill climb is optimized and evaluated on the same OOF predictions. With 14 correlated candidates, this can easily manufacture 0.001–0.004 of apparent OOF gain.

Compute:

1. Rank-transform each candidate’s OOF predictions separately inside its validation fold. Rank-transform each test prediction vector globally.
2. For meta-fold \(k\), use the other four folds to build a nonnegative rank ensemble:
   - Start with the best single candidate.
   - At each step, add one candidate with weight from `{0.05, 0.10, 0.20, 0.35, 0.50}`.
   - Optimize concatenated AUC on the four training folds.
   - Cap the ensemble at four distinct candidates; no replacement.
   - Require at least 0.0005 training-fold improvement to add a member.
3. Apply those weights to held-out fold \(k\) and to test.
4. Concatenate the five held-out predictions for honest meta-OOF. Average the five weighted test predictions.
5. Keep this candidate only if it improves honest meta-OOF and is positive on at least four of five folds.

Expected gain: +0.0005 to +0.0020 across the family, concentrated in small-\(n\) datasets and datasets where several boosters are essentially tied. It may show no gain where one model clearly dominates.

Cost: under a minute, small implementation effort, negligible runtime risk.

Verification: compare the honest meta-OOF prediction—not the OOF score used to learn weights—to the existing top-two and rank-average candidates. Across the 16 datasets, require a positive median delta and at least 10/16 wins. If this procedure selects a simple two-model average, believe it; the original hill climb was probably overfitting.

## 2. Build an empirical-Bayes evidence model, including hierarchical pair effects

This is materially different from ordinary one-hot logistic regression and from CatBoost CTRs.

For each outer training fold:

- Numeric columns:
  - Use 16 quantile bins for \(n<2{,}000\), otherwise 32.
  - Missing is one bin, not an additional indicator.
- Categorical columns:
  - Pool levels occurring fewer than three times into a rare level.
  - Encode each level using smoothed log evidence:

\[
w_c=\operatorname{logit}\left(\frac{s_c+20\mu}{n_c+20}\right)-\operatorname{logit}(\mu)
\]

where \(s_c\) is the positive count, \(n_c\) the level count, and \(\mu\) the fold prior.

Construct these encodings using an inner four-fold cross-fit. For outer validation and test, average mappings from the four inner training partitions so training and inference have similar support.

Then consider categorical×categorical and categorical×binned-numeric pairs. Keep a pair only when:

- At least 70% of rows belong to pair levels seen at least twice.
- The number of distinct pair levels is below \(n/2\).
- Its inner-OOF binned/log-evidence score beats both constituent features by at least 0.002 AUC.
- Keep at most 24 pairs.

Use hierarchical shrinkage for pairs. If \(q_{ab}\) is the probability implied by the two single-feature evidence terms:

\[
\tilde p_{ab}=\frac{s_{ab}+20q_{ab}}{n_{ab}+20}
\]

Encode only the residual pair evidence, \(\operatorname{logit}(\tilde p_{ab})-\operatorname{logit}(q_{ab})\).

Fit a strongly regularized logistic regression on the single and residual-pair evidence features. Generate its own prediction and a rank blend with the current best model.

Expected gain:

- +0.001 to +0.006 on small-\(n\), high-cardinality categorical datasets.
- +0.003 to +0.015 when the generator contains a few genuine pairwise categorical rules.
- Roughly 0 to +0.001 on smooth, large numeric datasets.

Cost: moderate implementation; approximately 2–6 minutes per dataset. The main risk is accidentally leaking pair selection or encodings across folds.

Verification: pair selection, rare-level pooling, bin boundaries, and evidence mappings must all occur inside the outer training fold. Require pair effects to have the same sign of improvement in at least three inner folds. A global target encoding before CV will produce very convincing fiction here.

## 3. Search a small algebraic feature grammar

Axis-aligned trees approximate diagonal, multiplicative, and radial boundaries inefficiently. Synthetic generators use those boundaries much more often than natural business data does.

For robust-scaled numeric features \(u_i\), stream the following candidates without materializing all of them:

- Unary: `abs(u_i)`, `u_i**2`
- For each \(i<j\):
  - `u_i + u_j`
  - `u_i - u_j`
  - `u_i * u_j`
  - `abs(u_i - u_j)`
  - `u_i / (1 + abs(u_j))`
  - `u_j / (1 + abs(u_i))`

Let missing values propagate as NaN.

Inside each outer training fold, split the training portion into two stratified halves. Score each candidate using a 32-bin evidence predictor trained on one half and evaluated on the other, then reverse the halves. Retain at most 32 candidates that:

- Improve over the better parent feature by at least 0.003 mean AUC.
- Improve in both directions.
- Are not more than 0.98 Spearman-correlated with an already selected transform.

For \(n<1{,}800\), tighten the threshold to 0.01 and cap at 12 transforms. Feed the selected transforms to one existing LightGBM configuration; do not reopen hyperparameter tuning.

Expected gain:

- +0.002 to +0.012 on numeric datasets with diagonal, product, ratio, XOR-like, or distance-based signal.
- Occasionally +0.02 if a generator expression is recovered almost exactly.
- Essentially zero on additive or categorical datasets.
- Family-wide expectation: about +0.0007 to +0.0025.

Cost: moderate implementation, 5–15 minutes at 50,000×32 if candidates are scored in chunks. Materializing thousands of columns is the main runtime/memory failure mode.

Verification: transform screening must be inside every outer fold. Inspect whether the same algebraic forms and feature pairs recur across folds. A transform selected in only one fold is probably noise.

## 4. Add a Gaussian-copula discriminant model

This is a cheap source of decision geometry absent from the portfolio.

For numeric datasets:

1. Fit a fold-local `QuantileTransformer(output_distribution="normal")`, using at most 1,000 quantiles.
2. Map missing numeric values to zero after transformation.
3. Fit:
   - `LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`
   - `QuadraticDiscriminantAnalysis(reg_param=0.5)` when \(n/p \ge 30\)
4. Rank-average LDA and QDA only if QDA improves at least three folds; otherwise use LDA.
5. Test a 20–30% rank blend with the best existing model.

Expected gain: +0.001 to +0.008 on correlated Gaussian-copula, elliptical, or quadratic all-numeric problems. Family-wide expectation is only +0.0003 to +0.001 because logistic regression already covers the easy linear cases.

Cost: low; seconds to about a minute. QDA instability is the only serious risk.

Verification: look for consistent improvement specifically where QDA and the tree models make weakly correlated errors. Reject immediately if covariance warnings or fold-to-fold AUC swings exceed about 0.02.

## 5. Use the 10,000 test rows to estimate unlabeled generator coordinates

This is the less-obvious synthetic-data bet.

For high-cardinality categorical columns, compute from training plus unlabeled test:

- `log1p(population_count(category))`
- Population-frequency percentile rank
- A parsed numeric value when at least 80% of nonmissing tokens contain a consistent integer or floating-point component

Feed these as additional numeric features to the evidence model. This can recover a latent coordinate when synthetic categories are generated from ordered bins, numbered states, or a frequency-ranked distribution. It also provides usable information for categories rare or absent in a 500-row training set.

To simulate this honestly during CV, population counts for an outer validation fold must use outer-training \(X\) plus validation \(X\), but never validation \(y\). That mirrors using train plus test covariates.

Also hash the complete row for all-categorical or low-cardinality datasets. If at least 2% of OOF rows have an exact training match, create an exact-match posterior using smoothing strength 2 and blend it through the honest ensemble procedure.

Expected gain:

- Usually zero.
- +0.002 to +0.015 on small-\(n\), high-cardinality data when category names or population frequencies encode latent order.
- +0.005 to +0.05 if exact discrete rows recur and their labels are highly consistent.

Cost: low, around 1–3 minutes. Runtime risk is negligible; false discovery risk is high.

Verification: parsed order or frequency effects must be stable across folds and across category levels, not driven by two extreme categories. For duplicate matching, report both OOF match coverage and test match coverage; good OOF performance with negligible test coverage is useless.

## 6. Blend a full-data booster with the fold bag on the six tiny datasets

The five test models underlying a CV prediction each see only 80% of the labels. That matters at \(n=500\) much more than at \(n=50{,}000\).

For the CV-best booster:

- Take the median fold `best_iteration`.
- Fit one model on 100% of training data using that iteration count.
- Rank-blend 50% full-data prediction and 50% existing five-fold prediction.

Before deploying, run a cheap learning-curve check: on each existing outer fold, compare the normal 80%-trained model against the same model trained on only 60%. Proceed only if 80% wins at least four folds.

Expected gain: +0.001 to +0.004 for some sub-1,800-row datasets; approximately zero for large datasets. It can hurt very noisy tiny datasets because the fold bag has lower variance.

Cost: one additional final fit plus five reduced-data checks; normally under 3 minutes on the small datasets.

Verification: the learning-curve condition is essential. Do not select the blend weight directly on predictions from a full model containing the validation observations.

## Ranking and cutoff

My ranking by expected gain per engineering cost is:

1. Cross-fitted ensemble selection
2. Empirical-Bayes evidence model with hierarchical pairs
3. Screened algebraic feature grammar
4. Gaussian-copula LDA/QDA
5. Unlabeled generator-coordinate and duplicate audit
6. Full-data/fold-bag blending

If I could implement only three, I would stop after the first three. They address three distinct remaining failure modes: ensemble overfit, discrete conditional structure, and non-axis-aligned numeric structure. I would still perform the exact-duplicate check during data loading because it is a few lines and can expose a rare, enormous opportunity.

## Verification across the family

The real unit of validation is the dataset, not the row.

- Freeze all thresholds and routing rules after using at most eight development datasets.
- Apply the unchanged recipe to the other eight.
- Report per-dataset AUC deltas, median delta, number of wins, and worst regression.
- For individual datasets, use a paired, class-stratified bootstrap of the two OOF prediction vectors. Repeat the five-fold split with three seeds only for finalists, especially below 1,800 rows.
- Treat improvements below 0.001 on one dataset as unresolved unless they repeat across datasets. A 10,000-row test set still has enough AUC sampling noise to make leaderboard differences of that size unpersuasive.

## Popular moves I expect to fail

- Pseudo-labeling: expected median effect −0.001 to −0.005. IID unlabeled test rows add no conditional information, and boosted-tree confidence is too optimistic. Even the 0.97-AUC cases usually reinforce boundary errors.
- SMOTE, class weighting, balanced subsampling, or focal loss: the target is already balanced. These change the effective objective away from the desired ranking problem and normally add variance.
- Probability calibration or threshold tuning: monotone calibration changes ROC AUC by exactly zero apart from ties; nonmonotone calibration can only make ranking worse.
- Global target encoding followed by CV: it will appear spectacular on the small/high-cardinality datasets and fail on test. Leakage through category statistics is often worth a fake +0.01 or more.
- Generic degree-two polynomial expansion: unlike the screened grammar, this adds hundreds of weak products simultaneously. Regularization does not fully rescue it at \(n=500\), and missingness makes the representation worse.
- PCA, autoencoders, or variance-based feature selection: synthetic signal is frequently low-variance or interaction-only. Unsupervised reconstruction quality has little relationship to AUC.
- Adversarial train/test reweighting: these datasets are likely IID. A discriminator above 0.5 will mostly learn rare-category sampling noise, especially with only hundreds of training rows.
- More seeds or more near-identical boosted models: perhaps +0.0001 to +0.0004 from variance reduction, but poor return under a 50-minute CPU limit. The existing hyperparameter-grid result is strong evidence that this avenue is exhausted.
- Blind ordinal encoding of arbitrary categories: trees invent meaningless adjacency. Only use order when token parsing or population-frequency behavior demonstrates a stable generator coordinate.
- Adding weaker models to an ensemble for “diversity”: error diversity is useful only when the candidate has conditional signal. A weak, decorrelated model usually just dilutes the ranking.
