# A/B/C implementation review — 2026-12-12

Scope: the approved loss-weighting plan, seed42 pilot, unchanged prepared data.
This is an assistant code-review pass plus executable checks, not an independent
human or second-agent review. Main checkout and historical artifacts are unchanged.

Reviewed config validation, formula/FP32 ledger, dataset/collator boundaries,
sample-count gradient normalization, validation, resume/RNG, trace persistence
and managed checkpoint export. No unresolved blocking issue was found.

Correctness evidence:

- Entire offline regression suite: **89 tests passed**, 74.572 seconds in the
  existing CUDA Python environment. Log is in the main checkout at
  `outputs/runs/semeval2024-abc-pilot-20261212/tests-full.log`.
- Nine weighting tests cover known formulas and marginals, invalid/missing cells,
  constant-one loss/gradient equivalence, metadata separation, weighted
  accumulation/remainder against a direct reference, matched initialization and
  batch order, weighted epoch-resume equivalence, missing-weight rejection, and
  managed calibration/export with ledger-tampering rejection.
- Existing tests retain model selection/calibration/test separation and saved
  metrics/checkpoint consistency. No network access in these tests.
- Review added a fail-fast guard for a weighted custom loader missing weights;
  resume errors retain the existing `training identity mismatch` prefix.
- `git diff --check` passed.

Numerical/runtime work remains a separate next step: common train-only FP16
preflight, then immutable pilot registration before A/B/C. Pilot must verify
identical initial model and per-epoch batch hashes, actual successful optimizer
updates/LR traces, unchanged data, and all three validation selections before
calibration. Training metrics or single-seed results are not proof of a robust
performance improvement or population FPR guarantee.

No seeds43/44, official dev/test evaluation, push or merge are part of this pilot.
