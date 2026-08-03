# Synthesis — what is left to gain (Claude vs Codex, 2026-08-03)

Two independent passes, neither seeded with the other's view:

- **Claude** (this session) — `claude-take.md`, written before reading the Codex report.
- **Codex `gpt-5.6-sol`, effort `xhigh`** — `codex-report.md`, run from an empty working directory
  so it could not read this repo. First attempt died on an MCP `HTTP 401` before producing output;
  the retry with `mcp_servers={}` produced a 13.7 KB report. The 401 line also appears in the
  retry transcript but is non-fatal — it is one of the four configured MCP servers failing to
  attach, not the model call.

## Agreed independently (high confidence)

Both sides, in their own words, reached these:

- **Probability calibration is worthless here.** ROC AUC is invariant to monotone transforms.
- **Class weighting / SMOTE / resampling is worthless.** The target is 49–51% positive in all
  sixteen datasets.
- **Generic degree-two polynomial expansion fails**, especially at n=500.
- **Global (non-fold-local) target encoding produces a spectacular fake gain.** We measured this
  ourselves in July (+0.055 CV, ~0 held-out) — two independent priors now agree on the mechanism.
- **More seeds and more hyperparameter variants of families already present are exhausted.**
  Codex puts it at +0.0001–0.0004; our own July measurement was +0.001 for seeds and +0.00001 for a
  wide grid.
- **PCA / autoencoders / unsupervised representation learning fails** on this data and budget.
- **The hill-climb ensemble can overfit its own OOF predictions and needs honest cross-fitted
  scoring.** Both flagged it; v9 already scores the hill-climb by re-fitting weights inside folds,
  which is the direction Codex's #1 formalizes.
- **Ordinal-encoding unordered categories is wrong** — Codex calls it "trees invent meaningless
  adjacency", which is the defect Claude's #1 identified in our own pipeline.
- **The unlabelled test rows are usable** (frequency/population statistics computed on train+test
  covariates only). Both proposed it, from different angles.

## Genuine disagreements — the forks

### 1. Pseudo-labelling on the small datasets

- **Claude**: +0.002 to +0.010 on the six sets with under ~1,800 training rows, where the test set
  is 6–20× the training set; gate on `n_train < 3000`.
- **Codex**: median **−0.001 to −0.005**, listed under "moves I expect to fail" — IID unlabelled
  rows add no conditional information, and boosted-tree confidence is too optimistic, so
  self-training reinforces boundary errors.
- **Crux**: whether the generating process is smooth enough that confident test predictions carry
  information the 500 training rows do not already contain. Cheap to settle: one sweep on the six
  small sets, private AUC, both directions.

### 2. Adding a deliberately weak but decorrelated ensemble member (k-NN, naive Bayes)

- **Claude**: +0.000 to +0.002 through the rank ensemble; nearly free.
- **Codex**: fails — "a weak, decorrelated model usually just dilutes the ranking"; error diversity
  only pays when the member carries conditional signal.
- **Crux**: whether the hill-climb's weight selection is disciplined enough to reject a member that
  hurts. With honest cross-fitted scoring it should be, which makes this low-risk to test.

### 3. Where the remaining hours go

- **Claude** would spend them on defect fixes and structural asymmetries (native categoricals,
  transductive statistics, more folds on small n) — hours of work, low risk.
- **Codex** would spend them on two new representations: an empirical-Bayes evidence model with
  hierarchically shrunk pair effects (#2), and a screened algebraic feature grammar (#3) — its two
  highest-expected-gain items, each a multi-hour build with fold-leakage hazards.
- **Crux**: three days remain and each sweep costs ~25 minutes of wall clock. Codex's items have
  the larger upside (+0.002 to +0.015 on subsets) and the larger chance of arriving unverified.

## Unique to Codex, worth taking

- **Screened algebraic feature grammar (#3).** Claude dismissed interaction features generically;
  Codex's version is different in kind: stream pairwise `+ - * abs-diff ratio` candidates, score
  each with a 32-bin evidence predictor on split halves *inside* each outer fold, keep at most 32
  that beat the better parent by ≥0.003 in both directions and are <0.98 Spearman-correlated with an
  already-kept transform, then feed them to one existing LightGBM. Synthetic generators use
  diagonal/product/ratio boundaries far more often than real business data does. This is the item
  Claude's take was wrong to wave away.
- **Empirical-Bayes evidence model with residual pair encoding (#2).** Smoothed log-evidence per
  level, then encode only the *residual* of a pair beyond what its two single-feature terms imply.
  A genuinely absent model class, not another tree.
- **Gaussian-copula LDA/QDA (#4).** Quantile-normal transform then LDA (and QDA when n/p ≥ 30).
  Seconds to run, different decision geometry.
- **Exact-duplicate audit.** Hash whole rows; if ≥2% of OOF rows have an exact training match,
  build an exact-match posterior. Ten lines, usually zero, occasionally enormous.
- ⭐ **Validation protocol.** Freeze all thresholds and routing rules using at most eight datasets,
  then apply the unchanged recipe to the other eight and report per-dataset deltas. We have been
  tuning on all sixteen — which is exactly how v6 earned +0.0072 offline and 0.000 on the
  leaderboard. This costs nothing and should have been our protocol from the start.
- **Full-data refit blended with the fold bag on tiny datasets (#6)**, gated by a learning-curve
  check (80% must beat 60% on ≥4 folds).

## Unique to Claude, worth keeping

- **The concrete defect**: our `nan_native_preprocessor` ordinal-encodes categoricals and hands them
  to LightGBM/XGBoost/CatBoost as numerics, disabling CatBoost's ordered target statistics and
  LightGBM's categorical splits. Codex named the principle; only the side that could see the code
  found the instance. Implemented behind `--native-categoricals`, sweep running.
- **10-fold on the small sets** (400 → 450 training rows per fold, ten test models instead of five).
- **Quasi-categorical numeric columns** (a numeric column with 12 distinct values is categorical
  wearing a numeric dtype). Adjacent to Codex's token-parsing idea, cheaper.

## What this changes about the optimizer stage

Both reports are lists of *offline* work. Neither is something a sandboxed model should invent in 50
minutes with no labels. That is the real conclusion for the agent design: the creative work belongs
here, with ground truth and unlimited retries, and the sandbox stage should execute a ranked
playbook of pre-validated moves and verify each against the public half — not brainstorm.
