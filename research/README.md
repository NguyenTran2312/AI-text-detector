# Local research snapshots

This directory publishes the scripts behind the local RAID/P0 investigations.
`snapshot_index.json` records the original relative paths and byte hashes. Copies
are preserved verbatim, rather than silently changing scripts referenced by old
reports. Dataset text, reviewer ledgers, scores, weights and serving packages are
not included. Check each original source's terms before obtaining inputs.

## What this archive supports

- Review the exact sampling, error-analysis and duplicate-screening code.
- Inspect `protocol.json` files for selection rules and matching thresholds.
- Reconstruct a local run when the required trusted artifacts and original
  layout are available. This is **not a fresh-clone one-command reproduction**.
  The current model package and source experiment artifacts are private local
  inputs, not downloadable from this repository.

Folders correspond to original run IDs under `<artifact-repo>/outputs/runs/`.
Scripts resolve inputs from `Path(__file__)` and some expect a sibling source
worktree named `AI-text-detector-domain-label`. Do not run snapshots in place:
their output paths are relative to their script directory. Copy the needed folder
to a **new scratch artifact workspace** with the original layout and populate its
documented inputs. Most scripts refuse existing outputs. If adapting paths or
layout, record a new script/protocol version and new output directory; do not
rewrite hashes in historical artifacts to make a check pass.

## Recorded investigations

| Folder | Purpose | Important limitation |
| --- | --- | --- |
| `raid-clean-frozen-20261213` | Download, stratify and score the approved clean probe | Evaluation needs the trusted frozen GPU package and SemEval overlap references; no hidden-test labels |
| `raid-error-analysis-20261213` | Analyze saved scores and local tokenizer prefixes | Requires private saved-score/data artifacts; no detector training |
| `p0-splits-20261214` | Original P0 preparation and structural verification | **Crowded policy is known to over-exclude data. Do not use this snapshot as the recommended final policy.** Film identity unverified |
| `p0-crowded-audit-20261214` | Diagnose common-phrase/group propagation | Amazon-local lower-bound reconstruction; no repaired policy or replacement split was executed |

See [P0 results](../docs/review/P0_DATA_PREPARATION_RESULTS.md) and
[crowded-policy review](../docs/review/P0_CROWDED_FINGERPRINT_POLICY_REVIEW.md).
Manual QA identities are intentionally not published; preserve their local
exposure ledger before creating another blind holdout. Human labels from the old
Amazon corpus are proxies, not individually authenticated authorship labels.

The runnable offline engineering tests live in [`tests/`](../tests). They use
synthetic fixtures and do not need a real dataset or serving checkpoint. Research
snapshot tests depend on the local layout above; they are not included in the
default `unittest discover -s tests` suite. Passing structural tests does not
validate detector performance or the scientific suitability of a dataset policy.
