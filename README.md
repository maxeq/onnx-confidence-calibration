# onnx-confidence-calibration

How to ship a **single calibrated confidence** out of an embedding/similarity model by baking score normalization + calibration **into the ONNX graph itself** — so the client thresholds one interpretable number and never parses metadata or maintains per-model threshold tables.

## The problem with raw cosine scores
Verification with metric-learning models gives an embedding; you compare to a template with cosine similarity and threshold. But a raw cosine is **not stable or interpretable**: the operating point drifts per model, per loss, per cohort. Clients end up hardcoding per-model thresholds that rot.

## The approach
Wrap the exported model so the ONNX graph emits a calibrated `confidence_pct`, with the calibration constants baked in as graph constants:

1. **Score normalization (T-norm).** Normalize the raw cosine against a fixed cohort of non-target ("impostor") scores baked into the graph → a stable `z_score`. (T-norm is the test-normalization trick from speaker verification: normalize against a non-target cohort so the operating point is consistent across users/sessions.)
2. **Calibration.** Map the z-score through the Gaussian-CDF of a per-model impostor null distribution (mean/std baked in) → `confidence_pct ∈ [0,100]`.

```
embedding → cosine vs template → T-norm (cohort baked in) → z_score
          → Gaussian-CDF (impostor μ,σ baked in) → confidence_pct   ← client thresholds here (e.g. ≥95)
```

## Why bake it into the graph
- **One number, one threshold.** Swap the loss function (triplet → ArcFace → SubCenter ArcFace → SupCon) and the client contract is identical — no per-loss tables, no client-side cosine math.
- **Tamper-resistant on-device.** When the model runs on-device, decision logic in the graph can't be moved by a compromised client layer.
- **Reproducible.** Calibration travels with the model, versioned with it.

## Evaluating it honestly
In-distribution EER flatters you. Prefer a **cross-source protocol**: fit calibration on impostor pool A, measure FAR on a pool B never seen in training, plus real positive captures for TAR.

## Run
```bash
python calibrate.py   # needs numpy — prints cosine -> z-score -> confidence_pct
```
The same constants become ONNX graph initializers at export time (see `calibrate.py`).

## License
MIT
