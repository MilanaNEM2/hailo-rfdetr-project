# Dataset decision proposal

**Common dataset proposal: COCO 2017 detection. A fixed starter subset is now included in the repository.** Both model families must be evaluated on the same image IDs and labels. Use pretrained models first; training a custom detector is outside the initial deployment task.

Prepared on 21 November: **100 evaluation images / 719 annotations / 70 categories**, **128 calibration images / 835 annotations / 74 categories**, with disjoint image IDs. Shared lists and download instructions: [`datasets/coco2017/`](../datasets/coco2017/README.md). All selected JPEGs were decoded/verified and their dimensions checked. No predictions or AP measurements have been produced yet.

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

Run `python scripts/prepare_coco.py` to reproduce the starter subset: official instance annotations and only the selected JPEGs. Pretrained weights are not downloaded. For final full validation, obtain all COCO 2017 validation images from the official page; its full detection JSON is already included in preparation. Do not use test2017 for initial local AP, since its ground-truth annotations are not publicly provided in the same way.

Additional full annotation files remain ignored; the selected JPEGs and subset annotation JSON files are committed. Optional full-file paths:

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

The original `coco-manifest` CLI checks local files and hashes; the preparation script handles downloads and ground-truth subsets, and the preview script decodes/verifies JPEGs. None resizes model inputs, calibrates a model or computes AP. The original CLI trusts the supplied split label and annotation provenance. Keep identical model-specific preprocessing for full/split comparisons and record resolution, normalization and color order. Raw ONNX outputs still require model-specific box/class decoding before COCO evaluation.
