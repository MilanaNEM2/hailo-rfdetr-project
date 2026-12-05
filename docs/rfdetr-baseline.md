# RF-DETR Nano: first real CPU experiment

## Recorded run, 21 November 2026

Pretrained **RF-DETR Nano**, RF-DETR 1.12.1, input 384×384, float32, batch 1,
PyTorch 2.9.1+cpu / torchvision 0.24.1+cpu. No training was performed.
Checkpoint SHA-256: `d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d`.

The fixed evaluation/calibration JPEGs and subset labels now come with a normal Git clone/pull. No separate COCO download is needed for these runs.

The fixed evaluation100 COCO val2017 selection contains 100 images and 719 annotations.
Official pycocotools bbox evaluation, confidence cutoff 0.001:

| Measurement | Result |
|---|---:|
| AP@[.50:.95] | 0.54513 |
| AP50 | 0.72507 |
| AP75 | 0.59050 |
| Mean CPU predict time | 361.69 ms |
| Median CPU predict time | 356.35 ms |
| p95 CPU predict time | 445.07 ms |

Four CPU threads, two excluded warmup calls. Timing includes preprocessing, forward
pass and postprocessing on decoded RGB images; excludes image loading, drawing,
model loading and saving. This small development subset is not the full COCO benchmark.
Laptop CPU results cannot establish Raspberry Pi or Hailo speed, accuracy or power.
Images shown to humans use confidence >=0.4; AP uses the lower threshold above.

## Reproduce on Windows / Python 3.12

Use a separate environment so the existing ONNX starter remains usable:

```powershell
py -3.12 -m venv .venv-rfdetr
.\.venv-rfdetr\Scripts\python.exe -m pip install --upgrade pip
.\.venv-rfdetr\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-rfdetr-lock.txt
.\.venv-rfdetr\Scripts\python.exe -m pip check
.\.venv-rfdetr\Scripts\python.exe scripts/run_rfdetr.py --limit 100
.\.venv-rfdetr\Scripts\python.exe scripts/export_rfdetr.py
```

See `scripts/prepare_coco.py --help` and `datasets/coco2017/README.md` for dataset
download options. Downloads require internet and disk space. The first model run
downloads official pretrained weights. If Windows pip reports a path-length error,
use a short project checkout path (for example `C:\work\hailo-rfdetr-project`).
The current machine used its existing NTFS short path, without changing system settings.
PyAV 16.1.0, SciPy 1.16.3 and NumPy 2.2.6 are pinned after import failures with newer
resolved versions on this machine. The lock records the complete working environment.

## Outputs and next work

- `artifacts/rfdetr-nano-cpu/`: predictions in COCO format, per-image times,
  summary, all 100 annotated JPEGs and a 20-image prediction contact sheet.
- `models/rfdetr-nano-onnx/rfdetr-nano.onnx`: real static batch-1/opset-17 export.
- `artifacts/rfdetr-nano-export/`: export checks, input tensors and full operator inventory.
- `experiments/rfdetr-nano-cpu/`: recorded reports, COCO predictions, 100 annotated JPEGs and the prediction contact sheet committed for the team.

The export contains 1422 nodes. The strict PyTorch-versus-ONNX ordered-output test
reported a mismatch on the third of three images; consult `export-report.json`
for query-assignment diagnostics. Export existence does not prove numerical equivalence
or Hailo compatibility. Keep this issue open before partitioning or quantization.
Operator support remains NOT_REVIEWED until checked against the actual Hailo toolchain.
Next: resolve export validation, compare a YOLO baseline on the same images, then
test parsing/compilation on a suitable Hailo Dataflow Compiler host. Device latency,
PCIe transfers, INT8 accuracy and power require the physical Pi/HAT.

Primary documentation: [RF-DETR inference](https://rfdetr.roboflow.com/latest/learn/run/detection/),
[export](https://rfdetr.roboflow.com/latest/exports/advanced/),
[PyTorch CPU versions](https://pytorch.org/get-started/previous-versions/).

Follow-up on6 December: [RF-DETR ONNX diagnosis and real float split](rfdetr-onnx-and-split.md). The previous raw mismatch is now diagnosed for the third image; task-level AP and split parity have been measured separately. DFC access is still pending.
