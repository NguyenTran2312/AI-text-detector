# Domain-label loss weighting

The encoder trainer supports three `loss_weighting` policies. The default,
`natural`, preserves the unweighted objective. `domain_label_independent` makes
each domain's weighted label shares equal the global training label shares;
`domain_label_balanced` gives each label half of every domain's loss mass.

For training counts n(d,y), domain total n(d), and global label share q(y):

- natural: w=1.
- domain_label_independent: w=n(d)*q(y)/n(d,y).
- domain_label_balanced: w=n(d)/(2*n(d,y)).

Counts are computed only from the actual training rows. No rows are resampled.
Weighted policies require source metadata and both labels in each training
domain. Global and per-domain loss mass are preserved up to FP32 rounding;
the independent policy also preserves the empirical global label prior.

`loss_weighting.json` records counts, the ordered train row hash, formula
weights and the actual FP32 weight for every training ID. Its identity is
bound into the training checkpoint; resume and managed export reject a changed
ledger. Weights and record IDs are removed before tokenization/model inputs.

The training objective is `sum(w * cross_entropy) / sample_count` across each
gradient accumulation window, including its final remainder. Validation loss
and metrics remain unweighted. Baseline trainers reject weighted policies.

`last.pt` includes the initial model tensor hash and an epoch trace containing
batch-ID sequence hashes, samples, attempted/successful updates, skipped AMP
updates, LR and gradient-scale history. Resume restores the paired trace,
optimizer, sampler and RNG state. `grad_scaler_init_scale` is an explicit
positive finite setting (default65536) for matched FP16 numerical preflights.

For an A/B/C comparison, use the same initialization, train rows, shuffle seed,
batch size and epoch budget. Select checkpoints on validation before scoring
calibration; select a separate threshold per frozen model. Treat calibration's
empirical FPR constraint as a development constraint, not a population guarantee.
No dev/test results should determine weighting formulas or configuration.
