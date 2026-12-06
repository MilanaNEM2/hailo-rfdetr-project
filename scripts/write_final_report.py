"""Write the final measurement table from validated whole-holdout results."""
import csv
import json
from run_rfdetr_hybrid import ROOT


def main():
    out=ROOT/'experiments/final-evaluation'
    r=json.loads((out/'summary.json').read_text())
    if r['status']!='COMPLETE':raise ValueError('Final evaluation is incomplete')
    config=json.loads((out/'frozen-config.json').read_text())
    rows=[]
    for mode,name in [('original','CPU float ONNX'),('dual','CPU + Hailo MLP0 + MLP1')]:
        metrics=r['metrics'][mode];timing=r['timing_ms'][mode]['total_ms']
        rows.append(dict(mode=name,images=r['images'],map50_95_percent=100*metrics['ap50_95'],
            map50_percent=100*metrics['ap50'],mean_model_decode_ms=timing['mean'],
            median_model_decode_ms=timing['median'],p95_model_decode_ms=timing['p95'],
            power_w='not measured',energy_j_per_image='not measured'))
    with (out/'measurements.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    cpu,hybrid=rows
    temp=r['maximum_observed_c'];ci=r['image_bootstrap_95ci_ms']
    text=f'''# Final frozen-configuration evaluation

## Status

Scheduler comparison and configuration selection are complete. All {r['images']} held-out images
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

The new project holdout consists of {r['images']} uniformly sampled COCO val2017 images,
seed 20261206, {r['annotations']} annotations, excluding the previous 100 development images and 128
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
| Images | {r['images']} | {r['images']} |
| mAP@[.50:.95] | {cpu['map50_95_percent']:.4f}% | {hybrid['map50_95_percent']:.4f}% |
| AP50 | {cpu['map50_percent']:.4f}% | {hybrid['map50_percent']:.4f}% |
| Mean model + decoding | {cpu['mean_model_decode_ms']:.2f}ms | {hybrid['mean_model_decode_ms']:.2f}ms |
| Median model + decoding | {cpu['median_model_decode_ms']:.2f}ms | {hybrid['median_model_decode_ms']:.2f}ms |
| p95 model + decoding | {cpu['p95_model_decode_ms']:.2f}ms | {hybrid['p95_model_decode_ms']:.2f}ms |
| Whole-board power / energy | Not measured | Not measured |

Mean latency reduction: **{r['latency_reduction_percent']:.2f}%**. Paired hybrid-minus-CPU difference:
{r['paired_dual_minus_cpu_ms']:.2f}ms, exploratory image-bootstrap95%CI[{ci[0]:.2f},{ci[1]:.2f}]ms.
One paired trial per image; this interval does not quantify all device/day/system variation.
Observed hybrid-minus-CPU AP change: {hybrid['map50_95_percent']-cpu['map50_95_percent']:+.4f} percentage points.
This fixed subset alone does not establish the statistical significance of AP differences.

Native PyTorch reference on the same {r['images']} images: mAP {100*r['native_pytorch_ap50_95']:.4f}%.
CPU ONNX-minus-native AP: {100*r['cpu_onnx_minus_native_ap']:+.6f} percentage points.
Native laptop timing has a different device and includes preprocessing; it is not used for a Pi speedup claim.

## Stage and temperature evidence

Mean hybrid stage times (including activation and host transfer in NPU calls):
'''
    for key,value in r['dual_stage_mean_ms'].items():text+=f'- `{key}`: {value:.2f}ms.\n'
    text+=f'''
Maximum observed CPU temperature: {temp['cpu_c']:.2f}C. Hailo sensor0: {temp['npu0_c']:.2f}C;
sensor1: {temp['npu1_c']:.2f}C. Current fault/throttle flags observed: {r['any_throttle_or_power_flag']}.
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
'''
    (ROOT/'docs/final-evaluation.md').write_text(text)
    print('Wrote final report and measurements.csv')


if __name__=='__main__':main()
