# Autonomous Agent Prediction (Beta)

Starter workspace for the Kaggle competition
[Autonomous Agent Prediction (Beta)](https://www.kaggle.com/competitions/autonomous-agent-prediction-beta).

The competition evaluates an autonomous ML agent on hidden binary-classification
datasets. A submission is a zip archive containing an ADK-style `agent.yaml`,
prompts, optional subagents, and optional skills. Each evaluation session runs in
a CPU sandbox, scores predictions with ROC AUC, and limits the agent to 60
minutes, 30 prediction submissions, and USD 2 of model usage.

## Current status

- Kaggle CLI 2.2.3 is installed and authenticated.
- The official public demo notebook is saved under `references/demo_notebook/`.
- A starter agent is implemented under `submissions/01_starter/agent/`.
- Competition rules have been accepted and the full official package has been
  downloaded and extracted under `competition_data/`.
- The deterministic starter was exercised on `train_01`; its probability blend
  scored 0.71169 Public AUC and 0.70840 Private AUC on the provided visible split.
- Official ADK compilation and end-to-end agent evaluation remain pending because
  the local evaluator dependencies and `.env` API credentials are not installed.

Refresh the official package with:

```bash
/tmp/kaggle-cli/bin/kaggle competitions download \
  autonomous-agent-prediction-beta \
  --path competition_data
```

The download should provide 16 training datasets, the official local evaluator,
submission validator, wheels, model catalog, and sample submission.

## Repository layout

```text
.
├── competition_data/          # Official files; gitignored
├── docs/competition-notes.md  # Task format, constraints, and initial plan
├── references/demo_notebook/  # Official public Kaggle demo
├── scripts/
│   └── package_submission.py  # Deterministic submission.zip builder
└── submissions/01_starter/
    ├── agent/                  # Root of the submitted archive
    │   ├── agent.yaml
    │   ├── prompts/
    │   ├── tools/
    │   └── skills/tabular-competition/
    └── output/                 # Local traces and reports
```

## Package the starter submission

```bash
python3 scripts/package_submission.py
```

This creates `submissions/01_starter/submission.zip` with `agent.yaml` at the
archive root. Validate the unpacked agent with Kaggle's own validator:

```bash
python3 competition_data/validate_submission.py \
  --agent-dir ../submissions/01_starter/agent
```

Check the exact CLI accepted by the downloaded validator with `--help` if Kaggle
changes its interface.

## First development loop

1. Install the official local requirements and wheels in a dedicated virtual
   environment as documented by Kaggle.
2. Validate the starter archive before spending model budget.
3. Run local evaluation on `train_01`, then on several structurally different
   datasets.
4. Record AUC, runtime, token cost, failure mode, and selected submissions for
   every iteration.
5. Change one component at a time: prompt, model choice, feature handling,
   subagent use, or selection policy.

The initial goal is a reliable agent that always produces valid predictions and
selects two sensible final candidates. Leaderboard optimization comes after
reliability and generalization across the 16 visible meta-datasets.
