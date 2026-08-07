# Autonomous Agent Prediction — a Kaggle competition agent

An autonomous agent for Kaggle's **[Autonomous Agent Prediction (Beta)](https://www.kaggle.com/competitions/autonomous-agent-prediction-beta)**
competition. You don't submit predictions — you submit an *agent* (a Google ADK
config of prompts, tools, and skills). Kaggle drops it into a locked, offline
Docker sandbox where it has 60 minutes, a $2 LLM budget, and 30 submission calls
to autonomously profile an unseen tabular dataset, train models, and select its
two final submissions. It's scored on a hidden test split by ROC AUC.

**Result:** **131 / 571** on the final private leaderboard (0.780; the best score
in the competition was 0.783). What's more interesting than the rank is that the
public leaderboard barely predicted the private one, and that our best private
submission was the one we scored *lowest* on public — see
[Results](#results) and the full post-mortem in
[`docs/final-results.md`](docs/final-results.md).

## Results

| Leaderboard | Score | Rank |
|---|---|---|
| Public | 0.818 | 286 / 571 |
| **Private** (decides ranking) | **0.780** | **131 / 571** |

Three things the final standings showed, measured across all 571 teams rather
than argued from theory ([`scripts/leaderboard_postmortem.py`](scripts/leaderboard_postmortem.py)):

- **Public did not predict private.** Spearman(public, private) = 0.404 overall,
  and **0.142** within the competitive band (public ≥ 0.80, n = 475). The teams
  ranked 1st, 2nd and 3rd on public finished 361st, 424th and 337th.
- **The private board is almost flat** — 0.777 to 0.783, with 241 teams tied at
  0.780. One AUC thousandth is worth roughly a hundred places.
- **Our best private submission was our worst public one.** The 2026-07-15
  fail-safe hardening build scored 0.816 public (our lowest) and 0.782 private
  (our highest — a tie for 2nd–27th overall). It was not among the two final
  submissions, because no manual selection was made and Kaggle defaults to the
  two best *public* scores.

The reliability work paid and the leaderboard-chasing did not. That is the
short version of [Findings](#findings).

## Approach

The design principle is **pre-build the deterministic machinery; let the model
steer.** The agent (gemini-3.5-flash) does not write modeling code from scratch;
it drives a pre-written, tested skill:

- **`train_baselines.py`** — fits Extra Trees, HistGradientBoosting, regularized
  logistic regression, LightGBM, and CatBoost with fold-safe 5-fold stratified
  CV, picks the CV-best model, and blends the top two. Gradient-boosting models
  are fed NaN natively (missingness carries signal). A heavily-regularized
  boosting variant is added on small datasets.
- **`profile_dataset.py`** — a machine-readable dataset profile (shapes, target
  balance, missingness, cardinality, identifier-like columns, train/test drift).
- **A discipline prompt** that encodes what the visible datasets taught us:
  select strictly by cross-validation (the public leaderboard is a small, noisy
  sample), submit a floor candidate early so a valid submission always exists,
  and fall back to the tested baseline instead of debugging self-written code.

## Engineering highlights

- **Docker-free local evaluation harness** (`scripts/run_local_eval_nodocker.py`)
  — the official evaluator needs a multi-GB Kaggle Docker image; this reimplements
  the sandbox interface with a subprocess in a temp dir, so the full agent loop
  (compile → tools → budget → scoring → trace) runs on a laptop at ~$0.05–0.22
  per end-to-end run.
- **Three real bugs fixed that the official demo also ships** — the sandbox
  provides no `target_col.txt` (inferred from the train/test column difference
  instead); the ADK skill runner executes scripts from a throwaway temp dir, so
  relative data paths break (resolved with a path-resolution shim); and the
  `run_skill_script` tool signature in the demo docs is wrong.
- **Empirical, sweep-validated iteration** — every modeling change is checked on
  all 16 visible datasets as a *policy* (mean private AUC, regressions) before it
  ships. Several plausible ideas were rejected this way (missing-indicator
  columns, target encoding, a wider hyperparameter grid) because they inflated CV
  without improving held-out score.
- **Cross-AI strategy review** — a second model (GPT-5.5) independently analyzed
  the plateau; the synthesis is in [`docs/cross-ai-audits/`](docs/cross-ai-audits/).

## Findings

The public score is stuck at ~0.817 across structurally different agents, and so
is a third of the leaderboard. The evidence (zero public movement from
sweep-validated offline gains; near-identical scores from very different model
portfolios; the official demo already at ~0.81) points to **~0.817 being the
public dataset's ceiling, not the agent's** — with a $2 budget and offline CPU,
most reasonable tabular agents converge to the same place.

That reading held up. Ranking is by a hidden *private* score, and when it was
revealed the entire field sat inside 0.777–0.783 while public spread over 0.04 —
public rank explained almost nothing (Spearman 0.142 among teams above 0.80).
The lever that mattered was never squeezing the public score; it was
**robustness and reliability**: fold-safe CV as the oracle, ensemble diversity,
and a guaranteed valid submission. The single most common failure in this
competition is an agent that burns its budget and submits nothing — the 205
teams with one submission averaged 0.7609 private against a 0.780 median.

The mistake worth recording is the opposite one. Late in the competition a
community analysis showed that an agent should trust the *inner* public split
when choosing among its own candidate submissions within a single run — a
correct result about a different ruler that we extrapolated into chasing the
*outer* Kaggle leaderboard across agent versions. Both are called "public". The
two builds produced under that theory won on public and lost on private.
Details, numbers and the reproduction commands are in
[`docs/final-results.md`](docs/final-results.md).

## Layout

```text
submissions/01_starter/agent/   # the submitted agent: agent.yaml, prompts/, skills/, tools/
scripts/                        # local eval harness, baseline sweep, packaging, scoring
docs/final-results.md           # final standings and the post-mortem
docs/competition-notes.md       # task format, constraints, per-dataset analysis
docs/cross-ai-audits/           # the cross-AI strategy synthesis
LOG.md                          # dated engineering log of the iteration
```

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -r competition_data/requirements.txt

# validate the agent compiles (needs the official competition package)
.venv/bin/python competition_data/validate_submission.py \
  --agent-dir "$PWD/submissions/01_starter/agent"

# sweep the deterministic baselines across all visible datasets
.venv/bin/python scripts/sweep_baselines.py

# full end-to-end agent run on one dataset, no Docker (needs an LLM key)
.venv/bin/python scripts/run_local_eval_nodocker.py \
  --submission-dir submissions/01_starter/agent --dataset train_01
```

## Notes

The official competition package (datasets, evaluator, demo notebook) is **not
redistributed here** — download it from the competition page and place it under
`competition_data/`. No API keys or credentials are included; the local harness
reads them from a gitignored `.env`.
