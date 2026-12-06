# Two MLP blocks on Hailo, 6 December 2026

The first two encoder MLP residual blocks now execute together on the real Hailo-8. CPU pre -> MLP0 HEF -> CPU attention bridge -> MLP1 HEF -> CPU back. This is still a partial RF-DETR deployment; the remaining model stays on CPU.

## Correctness and actual device scheduling

The bridge is extracted from the frozen QKV-disabled source between layer0 Add_1 and layer1 norm2 input. Five-part float CPU recomposition matches the full rewritten graph exactly on all100 evaluation images, maximum absolute error0.0. Bridge and component hashes are recorded in `float-validation.json`.

Both existing individually calibrated HEFs are reused unchanged. Each was calibrated with128 disjoint train images through its own float CPU pre-part. The layer1 calibration does not include quantization from layer0; therefore joint accuracy is measured on the actual two-HEF path, not assumed from the two individual experiments.

The Pi configures both HEFs on one VDevice with scheduling NONE. Each invocation explicitly activates its group, runs inference and deactivates it before the other group activates. This worked in the smoke run and both full experiments. Activation/deactivation, host quantization, transfer and contiguous-layout operations are included in timed execution. All ORT sessions use four CPU threads with spinning disabled; no CPU fallback is used for either selected MLP.

## 100-image task evaluation

| Metric | Original CPU | Two-block hybrid |
|---|---:|---:|
| AP@[.50:.95] | 54.5152% | 54.6403% |
| AP50 | 72.5070% | 73.0373% |
| AP75 | 59.0498% | 61.0330% |
| Mean model + box decoding | 400.71 ms | 381.35 ms |
| p95 model + box decoding | 403.66 ms | 386.86 ms |

This first sweep is about4.83% faster in mean time. Tiny positive subset AP changes do not demonstrate general accuracy improvement. The fixed100 images have been used for development, so final generalization claims require a larger unseen set.

## Balanced same-run comparison

20images x4repeats,80trials per mode, two excluded warmups per mode, cyclic order so each mode occupies each position once per image. All four modes keep both HEFs configured and share the same activation method and resident CPU sessions. This isolates incremental benefit fairly within this run, although its absolute times need not match earlier standalone scripts.

| Configuration | Mean model + box decoding |
|---|---:|
| Original CPU | 403.22 ms |
| MLP0 only on Hailo | 394.34 ms |
| MLP1 only on Hailo | 392.17 ms |
| Both MLPs on Hailo | 387.59 ms |

Two-block difference versus CPU: -15.63ms, image-cluster bootstrap95%CI[-16.53,-14.78]ms, about3.88% less time. Versus MLP0-only: -6.75ms, CI[-7.62,-5.44]. Versus MLP1-only: -4.59ms, CI[-5.72,-3.20]. The joint path is measurably faster than each individual path on this development workload; savings do not simply add across earlier separate runs.

Two-block stage means: CPU pre17.01ms, first NPU invocation5.89ms, CPU bridge13.04ms, second NPU invocation6.03ms, CPU back336.02ms; remaining time is mainly box decoding. CPU back is still the dominant bottleneck. Per-stage calls include lightweight timer instrumentation. Reported before/after profile temperature is saved in raw telemetry; final66.4C and throttle flags0x0. This is not a continuous peak-temperature or energy measurement.

Timing scope: frozen preprocessed tensor through model and box decoding. Excludes JPEG IO, resizing, normalization, model loading and rendering. Confidence intervals are exploratory and apply to this fixed small subset. No power claim.

## Reproduction

Use the laptop ONNX environment:

```text
scripts/prepare_dual_mlp.py
```

This writes `models/rfdetr-dual-mlp/bridge.onnx` and validates all100 float outputs. Existing models/HEFs are prepared as described in `mlp1-offload.md` and `thread-control.md`. Copy the bridge and scripts preserving paths to the Pi, then use `.venv-hailo/bin/python` before each command:

```text
scripts/run_dual_mlp.py --limit 3 --output-dir artifacts/rfdetr-dual-smoke
scripts/run_dual_mlp.py --output-dir artifacts/rfdetr-dual-mlp-pi
scripts/run_dual_mlp.py --profile --output-dir artifacts/rfdetr-dual-mlp-profile
```

Render saved predictions outside the measured workload:

```text
scripts/render_coco_preview.py artifacts/rfdetr-dual-mlp-pi/dual-predictions.coco.json --output artifacts/rfdetr-dual-mlp-pi/predictions-preview.jpg
```

Evidence is in `experiments/rfdetr-dual-mlp/`: exact float check, both100-image prediction sets, raw200accuracy timing rows, raw320profile rows, exact hashes and prediction preview. Model binaries remain local. Seventeen existing tests pass; the new path additionally passed actual dual-device smoke,100-image evaluation and balanced profile.

Next investigate scheduling/context-switch overhead before adding more MLPs; compare any scheduler change against the same CPU and single-block controls and repeat accuracy evaluation.
