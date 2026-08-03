# Claude's independent take — what is left to gain, 2026-08-03

Written before reading the Codex report. Ranked by expected gain per unit of implementation cost.
Numbers are my priors, to be replaced by sweep measurements on the sixteen visible datasets.

## 1. We are feeding CatBoost and LightGBM ordinal integers instead of declaring categoricals

Our `nan_native_preprocessor` runs every categorical column through `OrdinalEncoder` and hands the
result to LightGBM, XGBoost, CatBoost and HGB as if it were numeric. That silently disables the
one thing CatBoost exists for — ordered target statistics on categorical features — and stops
LightGBM from using its native categorical splits. An ordinal code makes the model ask "is
category id < 7", which is meaningless for an unordered column.

Fix: pass `cat_features=` to CatBoost and `categorical_feature=` / `astype("category")` to
LightGBM, on the raw (unencoded) frame with NaN preserved.

- Expected: +0.002 to +0.010 on the categorical-heavy datasets, ~0 on the all-numeric ones.
- Cost: small; the preprocessing branch already exists, this is a second branch that skips it.
- Risk: CatBoost's own encoders are slower on high cardinality; watch the 50-minute budget.
- Verify: sweep, private AUC, per dataset, split by categorical column count.

**This is my top pick and it is a defect, not an enhancement.** The community pack that 106 teams
sit on does declare its categoricals.

## 2. The 10,000 test rows are unlabelled data we are not using

Six of sixteen datasets have fewer than 1,800 training rows, and every one has exactly 10,000 test
rows. On the 500-row sets the test set is twenty times the training set. Two distinct moves:

- **Transductive statistics.** Anything unsupervised — frequency/count encoding, quantile bins,
  K-Means cluster ids, rare-category collapsing, missingness patterns — should be estimated on
  train and test *combined*. No labels are involved, so no leakage, and the estimate is 20x better
  on the small sets.
- **Pseudo-labelling.** Train the ensemble, take the most confident test rows (say the top and
  bottom deciles of predicted probability), add them with hard labels, retrain. Standard
  self-training. On a smooth synthetic generating process I expect this to bite exactly where the
  training set is starved.

- Expected: +0.002 to +0.010 on the six small sets, ~0 elsewhere. Pseudo-labelling is the riskier
  half (confirmation bias) and should be gated on `n_train < 3000`.
- Cost: transductive statistics are cheap; pseudo-labelling doubles training time.
- Verify: sweep restricted to the small sets, and check the large sets do not regress.

This is the idea I would least expect to see in a generic answer, because it needs the
`n_test >> n_train` asymmetry to be noticed first.

## 3. A regularized stack instead of the hill-climb

Greedy forward selection with replacement is a constrained special case of a linear stack: it can
only assign non-negative, quantized, uniform-denominator weights. A ridge or logistic meta-model on
the out-of-fold rank matrix can assign unequal and negative weights, which is how a member that is
individually mediocre but decorrelated earns its place.

- Expected: +0.001 to +0.003 on datasets with enough out-of-fold rows to fit a meta-model
  (`n_train >= 5000`); on the small sets I expect the hill-climb to win because it cannot overfit
  as hard.
- Cost: tiny (a `LogisticRegression` on a ten-column matrix).
- Verify: sweep; compare `hillclimb` vs `stack_lr` per dataset and gate by `n_train`.

## 4. More folds where folds are the bottleneck

At 500 training rows, 5-fold means fitting on 400 rows. 10-fold means 450, and the averaged test
prediction is over ten models rather than five.

- Expected: +0.001 to +0.003 on the small sets, ~0 above ~5,000 rows, and it costs double the fits
  exactly where fits are cheapest.
- Cost: one argument.
- Verify: sweep with `--folds 10` restricted to the small sets.

## 5. Quasi-categorical numeric columns

Synthetic generators quantize. A numeric column with 12 distinct values is a categorical column
wearing a numeric dtype, and the linear members in particular would rather have it one-hot encoded
than scaled. Detect by unique-count threshold and route accordingly.

- Expected: +0.000 to +0.005, concentrated on whichever datasets happen to have such columns.
- Cost: small.
- Verify: sweep; also just count how many such columns exist across the sixteen — if the answer is
  zero, this is a non-idea and should be dropped without a sweep.

## 6. One cheap decorrelated member for the ensemble to pick up

A k-NN on scaled numerics, or a Naive-Bayes-ish model. Individually weak, but wrong in a different
direction from trees and linear models, which is what a rank ensemble wants.

- Expected: +0.000 to +0.002, entirely through the ensemble.
- Cost: trivial.

## What I expect to FAIL, stated so it can be checked

- **Probability calibration** (Platt, isotonic). ROC AUC is invariant to any monotone transform of
  the scores. Any gain measured from calibration alone is noise or a bug. Confidence: near-total.
- **Polynomial / pairwise interaction features fed to the boosted trees.** Trees construct
  interactions natively; adding products mostly adds correlated noise columns. I expect ~0 and
  possibly negative on the small sets. (Feeding them to the *linear* member is a different, weaker
  claim — the spline logistic already covers the univariate part of it.)
- **Target encoding for CatBoost.** It computes ordered target statistics internally; an external
  encoder duplicates it and reintroduces the fold-alignment leak we already measured once.
- **Class weighting / resampling.** The target is 49-51% positive in every dataset. There is
  nothing to rebalance.
- **Deep stacks (two or more meta-levels).** At 500 rows there is not enough out-of-fold signal to
  fit a second level without overfitting it.
- **Neural embeddings of categoricals / denoising autoencoders.** CPU only, minutes not hours,
  and n is too small for representation learning to pay off.

## If I had time for three

1, 2, 3 — in that order. #1 because it is a defect with a large upside on a subset of the family,
#2 because it exploits a structural asymmetry nobody is exploiting, #3 because it is nearly free.
