# Local GPU inference — stage 1

Scope: a cached Python inference adapter and an immutable deployment package.
There is no API/web application in this stage. No model training, recalibration,
new dataset split or final-test-based model selection is performed.

## Validation selection

`configs/serving_candidates.semeval2024.json` declares A/B/C with seeds42/43/44.
The selector reads the original validation reports at cutoff0.5, verifies their
frozen hashes, recomputes macro-F1 from saved validation scores, and checks the
model/data/config lineage. Calibration scores and final-test results do not
enter selection.

The deterministic rule first maximizes the arm's mean validation macro-F1 over
the same seeds, then maximizes validation macro-F1 within that arm to choose
one serving checkpoint. Ties use arm, seed, then model hash ascending.
This chooses a deployment artifact; it does not replace three-seed research
results with the best seed or claim a fresh blind performance estimate.

For the existing evidence, arm means are A0.9039625117578465,
B0.9072818008589711 and C0.9040884243513161. The selected artifact is
**B-seed44, epoch2**, validation macro-F1@0.5 **0.9175068685543231**.
Its existing calibration threshold remains **0.969521701335907**.

## Build the package

Use the existing compatible CUDA Python environment. The artifact root must
contain the three registered experiment directories; all source paths in the
candidate specification are relative to that root.

```powershell
python -B package_serving.py --candidates configs/serving_candidates.semeval2024.json --artifact-root <experiment-outputs-runs> --output outputs/runs/local-gpu-serving/package
```

The command reads existing artifacts only and refuses an existing output.
It verifies managed training completion for the selected source, then copies
the complete original model bundle and the exact threshold bytes. Source
artifacts are never rewritten. The result contains:

- `serving.json`: package identity, member hashes, selected model, runtime,
  dependency versions, inference-code fingerprints and source completion.
- `selection.json`: validation rule, all candidate metrics, means and evidence.
- `model/`: unchanged native model-stage bundle, including tokenizer and weights.
- `threshold.json`: unchanged calibrated rule, bound to model and calibration split.

The original native bundle remains a canonical CPU scoring artifact. The
outer serving manifest explicitly declares a **CUDA0 FP32** runtime; it does
not relabel the inner bundle as GPU or change its original manifest/hash.
The package can be moved independently of original experiment directories.
It still requires the compatible source modules and dependency versions.
Hashes prove consistency, not authenticity of an untrusted pickle; use only
trusted local artifacts, never a user-supplied model upload.

## Load once and predict

```python
from src.serving import FrozenGpuDetector

detector = FrozenGpuDetector("outputs/runs/local-gpu-serving/package")
result = detector.predict("An English passage to analyze.")
print(result.score, result.prediction, result.truncated)
```

The model/tokenizer load once per instance. Calls are serialized, use eval and
inference mode with autocast disabled, retain max_len/batch32/right padding/
truncation/CLS pooling, and apply the frozen inclusive cutoff. No CPU fallback,
FP16, quantization or threshold refitting is permitted by this manifest.
Changing inference code or critical dependency versions requires exporting and
verifying a new package with the same source weights/rule.

`predict_records` also accepts ordered `Record` objects; labels/source/generator
are not model inputs. Results contain score, class0/1, actual threshold,
input/processed token counts, truncation flag and artifact/model IDs. Input
text is not retained in the result or logged by the adapter. The score is not
a calibrated probability of real-world authorship. Long text is truncated
according to the original model window; a UI must expose that limitation.

## Verification before API/web

Offline tests cover deterministic validation ranking, equal seed sets,
validation/model/split bindings, frozen threshold/weight byte preservation,
portable loading, tampering/collisions, CUDA-only startup, dependency/code
drift, cached resources, inclusive/reject-all decisions, input order,
truncation, invalid inputs and score sanity. Tiny untrained local models and a
recording backend test contracts; these are not performance experiments.

Real CUDA verification must compare the selected package against saved
validation/calibration GPU scores, using the original batch context and
single/mixed requests near the frozen cutoff. Check decisions explicitly;
report numerical differences rather than silently changing thresholds or
asserting bit-equivalence across shapes/devices. Do not read final test to
choose or fix the deployment artifact.

The service remains a research/portfolio demo. Historical test results and
their CPU/GPU warnings remain separate evidence, not acceptance criteria for
selecting this serving checkpoint. No claim of population FPR≤5% follows from
calibration. The stage1 review records the actual executed checks and any
remaining blocker before API/web work.
