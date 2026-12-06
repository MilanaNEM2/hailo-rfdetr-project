# Final frozen-configuration evaluation

## Status

Scheduler comparison and configuration selection are complete. All 200 held-out images
completed. Accuracy, latency and observed temperature
are measured. Whole-board power and energy remain **NOT MEASURED** because an external meter is unavailable.
That requirement is not claimed complete; see `power-measurement.md`.

## Configuration and protocol

RF-DETR Nano pretrained weights; first two encoder MLP residual blocks on real Hailo-8,
CPU pre/attention bridge/back. Raspberry Pi 5 16 GB, AI HAT+ 26 TOPS, HailoRT 4.23.0.
Manual sequential HEF activation; four ORT threads, spinning disabled, batch 1, 384x384.
Models and runner were frozen before holdout inference; hashes and freeze time:
`experiments/final-evaluation/frozen-config.json`.

The completed guarded ABBA scheduler check used five development images in each of four blocks.
Round-robin's CPU-adjusted advantage was only 0.51 ms, insufficient evidence of meaningful improvement.
The established manual mode was retained. No additional MLPs or precision variants were selected on this holdout.

The new project holdout consists of 200 uniformly sampled COCO val2017 images,
seed 20261206, 1438 annotations, excluding the previous 100 development images and 128
train calibration images. This is not a new domain or necessarily unseen data for the pretrained model's authors.
JPEGs, original-license metadata, labels and frozen manifest are shared in the repository.

Both modes see the exact same frozen native-preprocessed tensors. Execution order alternates by image.
Two warmups per mode per batch are excluded. Temperature control and short batches were used consistently
for both modes; full settings are in the frozen configuration. These measurements do not establish
sustained throughput or energy efficiency.

## Whole-holdout measurements

Latency below covers model execution and box decoding. It excludes JPEG IO, resizing/normalization,
model loading, warmups, checkpoint writes and cooling waits. It must not be labelled full application latency.
COCO AP is evaluated once over combined predictions from all chunks, not averaged from chunk AP.

| Metric | CPU float ONNX | Two-MLP hybrid |
|---|---:|---:|
| Images | 200 | 200 |
| mAP@[.50:.95] | 53.6561% | 52.9830% |
| AP50 | 70.8252% | 69.8978% |
| Mean model + decoding | 403.89ms | 384.33ms |
| Median model + decoding | 401.69ms | 383.06ms |
| p95 model + decoding | 417.34ms | 391.77ms |
| Whole-board power / energy | Not measured | Not measured |

Mean latency reduction: **4.84%**. Paired hybrid-minus-CPU difference:
-19.56ms, exploratory image-bootstrap95%CI[-20.69,-18.46]ms.
One paired trial per image; this interval does not quantify all device/day/system variation.
Observed hybrid-minus-CPU AP change: -0.6732 percentage points.
This fixed subset alone does not establish the statistical significance of AP differences.

Native PyTorch reference on the same 200 images: mAP 53.6561%.
CPU ONNX-minus-native AP: -0.000003 percentage points.
Native laptop timing has a different device and includes preprocessing; it is not used for a Pi speedup claim.

## Stage and temperature evidence

Mean hybrid stage times (including activation and host transfer in NPU calls):
- `cpu_pre_ms`: 15.97ms.
- `first_npu_ms`: 5.88ms.
- `cpu_bridge_ms`: 10.78ms.
- `second_npu_ms`: 5.99ms.
- `cpu_back_ms`: 336.33ms.

Maximum observed CPU temperature: 57.85C. Hailo sensor0: 40.50C;
sensor1: 40.76C. Current fault/throttle flags observed: False.
These are sampled maxima, not guaranteed physical peaks. The earlier shutdown cause remains unknown;
this completed guarded run does not diagnose that incident or guarantee the PSU's condition.

## Reproduction and remaining work

1. Follow `guarded-runs.md` and the existing model-preparation guides. Verify all frozen hashes.
2. `scripts/prepare_rfdetr_eval_inputs.py --manifest datasets/coco2017/holdout200.json --output-dir artifacts/rfdetr-holdout-inputs --filename evaluation200-nchw.npy` in the pinned RF-DETR environment.
3. On Pi: `.venv-hailo/bin/python scripts/run_final_holdout.py`. Existing complete chunks are verified;
   stopped chunks require review and are never silently retried. Any guard failure stops the series.
4. On the reporting machine: `scripts/summarize_final_holdout.py`, then `scripts/write_final_report.py`.

Raw predictions,400 image timing rows, guard summaries, telemetry and native-reference results
are under `experiments/final-evaluation/`. Tensor arrays and proprietary/model binaries remain local.
The CSV table is generated from the same validated JSON. No data are imputed for missing power measurements.

Remaining external measurement: whole-board watts and joules/image using suitable instrumentation.
This report covers the frozen two-MLP CPU/Hailo path. Further architectural variants require a separate study.
