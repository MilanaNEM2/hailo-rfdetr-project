# Dataset decision proposal

**Proposed common dataset: COCO 2017 detection.** Both model families must be evaluated on the same image IDs and labels. Use pretrained models first; training a custom detector is outside the initial deployment task.

Sources: [official download page](https://cocodataset.org/#download), [official dataset download description](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm), [COCO evaluation tools](https://github.com/cocodataset/cocoapi), [RF-DETR export guide](https://rfdetr.roboflow.com/latest/exports/basics/).

## Separate purposes

| Purpose | Proposed data | How to report |
|---|---|---|
| First sanity checks | 10–20 fixed `val2017` images | Smoke test only, not a benchmark |
| Development comparison | 100 fixed `val2017` images, seed 42 | Preliminary subset result with image IDs |
| Final accuracy evaluation | All 5,000 `val2017` images if practical | COCO bbox AP @[.50:.95], plus AP50 if useful |
| Hailo calibration | Initially 128 `train2017` images, seed 42 | Proposed starting count, not a vendor requirement; adjust after calibration study |

Keep calibration and evaluation image IDs disjoint. Do not tune calibration repeatedly against final validation results without documenting that use. Preserve COCO's category IDs: they are not the same as contiguous class indices. Confirm the actual RF-DETR checkpoint's output convention and map YOLO classes before evaluating.

## Obtaining data

No COCO images or pretrained weights are downloaded by the starter. Download COCO 2017 **validation images** and **2017 train/val instance annotations** from the official page. Training images are a much larger separate download; decide whether to obtain that archive or an explicitly tracked train subset before calibration. Do not use test2017 for initial local AP, since its ground-truth annotations are not publicly provided in the same way.

Expected local paths (all ignored by Git):

```text
data/coco/annotations/instances_train2017.json
data/coco/annotations/instances_val2017.json
data/coco/train2017/000000000009.jpg
data/coco/val2017/...
```

Once matching official files are available:

```powershell
.\.venv\Scripts\python.exe -m hailo_project coco-manifest --annotations data/coco/annotations/instances_val2017.json --image-root data/coco/val2017 --split val2017 --purpose evaluation --count 100 --seed 42 --output artifacts/manifests/eval100.json
.\.venv\Scripts\python.exe -m hailo_project coco-manifest --annotations data/coco/annotations/instances_train2017.json --image-root data/coco/train2017 --split train2017 --purpose calibration --count 128 --seed 42 --output artifacts/manifests/calibration128.json
```

The manifest tool selects images deterministically and checks files and SHA-256 hashes. It does not download, resize, decode, batch, calibrate or compute AP. It trusts the supplied split label and official annotation provenance; verify these manually. Keep identical model-specific preprocessing for full/split comparisons and record resolution, normalization and color order. Raw ONNX outputs still require model-specific box/class decoding before COCO evaluation.
