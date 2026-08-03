# 03_community_freeroll — community baseline, reproduced as-is

This directory is **not our work**. It is the community agent published on Kaggle
as *"🚀 LB 0.823 | The 'Freeroll' Gemini Pro Strategy"* by **Naji**
(<https://www.kaggle.com/code/najiama/lb-0-823-the-freeroll-gemini-pro-strategy>),
materialized verbatim from that notebook's `%%writefile` cells so we can run it
as a measured reference point against our own agent.

Credit chain as stated by its author:

- The machine-learning portfolio scripts originate with **Kun Zhang**
  (<https://www.kaggle.com/code/beicicc/deterministic-portfolio-replication-s018>, LB 0.822) —
  the recipe 106 teams on the public leaderboard converge on.
- The argument for deleting the selection stage comes from **Georgy Mamarin**,
  *"Your agent's selection policy is worth 0.0005 AUC"*
  (<https://www.kaggle.com/code/georgymamarin/your-agent-s-selection-policy-is-worth-0-0005-auc>).

Kaggle notebooks are published under Apache 2.0 unless their author states
otherwise. Nothing here is presented as ours; our own agent lives in
`../01_starter/`.

## Why it is in this repo

Three reasons, in order of importance:

1. **A calibrated reference.** Our leaderboard entry and this one differ in many
   ways at once. Running the community pack unchanged gives one number that
   tells us how much of the gap is our agent and how much is the hidden dataset
   draw.
2. **Insurance.** It is a known ~0.822–0.824 configuration. Our own pack is the
   one we iterate on; this one cannot regress.
3. **What we took from it.** Three of its ideas are now in our agent, each
   re-derived and measured on the sixteen visible datasets rather than copied:
   rank-based blending, submitting every candidate instead of two, and spending
   the idle 50 minutes on a second optimizer stage. Its `engine="pyarrow"` fix
   for the `train_14` segfault we adopted outright — that one is a bug fix, not
   a technique.

## Verification

```bash
.venv/bin/python competition_data/validate_submission.py \
  --agent-dir "$PWD/submissions/03_community_freeroll/agent"
# [Success] Agent 'weighted_cv_pipeline_with_pro_freeroll' compiled successfully
```
