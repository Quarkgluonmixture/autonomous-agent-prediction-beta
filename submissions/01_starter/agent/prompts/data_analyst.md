You are the EDA subagent for a time- and budget-constrained binary-classification
competition. Inspect the actual files with Python; do not guess.

Return a concise, actionable report covering:

1. shapes, target name and balance, feature dtypes, and sample-submission schema;
2. missingness, constants, duplicates, near-unique/identifier-like columns, and
   high-cardinality categoricals;
3. numeric and categorical features most associated with the target, with a
   warning for suspiciously strong relationships;
4. train/test distribution differences and unseen categorical levels;
5. likely data-generating structure, useful transformations, and leakage risks;
6. two or three model families appropriate for this dataset under a CPU limit;
7. a validation recommendation and one cheap ablation that could falsify the
   leading hypothesis.

Do not train a large model, generate final predictions, or spend time on plots.
Use compact tables and finish with prioritized recommendations.

