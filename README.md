# Autonomous Agent Prediction — a Kaggle competition agent

An autonomous agent for Kaggle's **[Autonomous Agent Prediction (Beta)](https://www.kaggle.com/competitions/autonomous-agent-prediction-beta)**
competition. You don't submit predictions — you submit an *agent* (a Google ADK
config of prompts, tools, and skills). Kaggle drops it into a locked, offline
Docker sandbox where it has 60 minutes, a $2 LLM budget, and 30 submission calls
to autonomously profile an unseen tabular dataset, train models, and select its
two final submissions. It's scored on a hidden test split by ROC AUC.

**Result:** public **~0.817** (modal band, ~top third of 130 teams); final
ranking is by a *private* leaderboard announced after the 2026-08-06 deadline —
see [Results](#results). What's more interesting than the score is *why* it
plateaus — see [Findings](#findings).

## Results

| Leaderboard | Score | Standing | Status |
|---|---|---|---|
| Public | 0.816–0.817 | modal band, ~top third of 130 teams | final |
| **Private** (decides ranking) | _pending_ | _pending_ | announced after the 2026-08-06 deadline |

Final ranking is by the **private** leaderboard — a *different* hidden dataset
from the public one — so the public standing above is not the final result. The
public band is crowded with agents that converge to the same score; the bet here
is that a robust, CV-validated, reliably-completing agent generalizes better to
the unseen private dataset (see [Findings](#findings)).

<!-- RESULTS PLACEHOLDER — update the private score + final rank here after the results drop (~2026-08-07) -->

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

The competition ranks on a *private* leaderboard drawn from a **different** hidden
dataset. So the lever that matters is not squeezing the public score but
**robustness and reliability that generalize to an unseen dataset**: fold-safe CV
as the only oracle, ensemble diversity, and a guaranteed valid submission (the
most common failure is an agent that burns its budget and submits nothing).

## Layout

```text
submissions/01_starter/agent/   # the submitted agent: agent.yaml, prompts/, skills/, tools/
scripts/                        # local eval harness, baseline sweep, packaging, scoring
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
