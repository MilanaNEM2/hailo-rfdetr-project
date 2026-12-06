# Fixed starter image lists

Prepared on 21 November 2026 from official COCO 2017 instance annotations. The fixed 228 JPEGs and two subset annotation JSON files are included in Git, alongside manifests and hashes. Full annotation files and the download archive remain ignored.

| File | Purpose |
|---|---|
| `evaluation100.csv` / `.json` | 100 fixed validation image IDs, classes, sizes, hashes and official URLs |
| `calibration128.csv` / `.json` | 128 disjoint training image IDs for initial calibration work |
| `smoke-image-ids.json` | First 20 sorted IDs in evaluation100, for quick checks |
| `summary.json` | Object/class counts, bytes and disjointness check |

Selection is deterministic: sort official images by ID, `random.Random(42).sample`, then sort the selected IDs. Evaluation100 has 719 object annotations covering 70 of 80 COCO categories. It is neither class-balanced nor a substitute for full `val2017` evaluation. Calibration128 has 835 annotations covering 74 categories; 128 is a proposed starting count, not a vendor requirement.

## Get the shared files

A normal `git clone` or `git pull --ff-only` includes the fixed images and subset labels; no separate dataset download or Git LFS is needed for this starter set. Do not replace these files for individual experiments. Create separate ignored output folders for new runs.

Recorded RF-DETR predictions, 100 annotated images and the contact sheet are in `experiments/rfdetr-nano-cpu/`. These are a frozen experiment snapshot; reruns write to ignored `artifacts/`.

## Optional: reproduce local files

From the repository root after setting up Python:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_coco.py
```

Downloads the official annotation ZIP (~241 MiB), extracts the two detection JSON files, and downloads the selected 228 JPEGs individually (~35 MiB combined). No full training image archive is needed. Expect about 750–800 MiB local disk use including the archive and full JSON. Existing downloads are reused; compare hashes with the committed manifests if recovering damaged files.

Source URLs use public HTTP endpoints linked by the official COCO download page. Recorded SHA-256 values fingerprint files retrieved for this project; they are not publisher-signed checksums. See [COCO terms](https://cocodataset.org/#termsofuse) for source data/image terms. The selected images are redistributed here unchanged. COCO images retain their original image-specific licenses; `images[].license`, `licenses` and source URLs are preserved in both subset annotation JSON files. Check the relevant image license before reuse outside this project.

Optional local preview:

```powershell
.\.venv\Scripts\python.exe -m pip install Pillow
.\.venv\Scripts\python.exe scripts/preview_coco.py
```

Open `data/coco/preview-evaluation20.jpg`. Green rectangles are **ground truth**, not predictions. The preview command decodes/verifies all selected JPEGs and checks dimensions. COCO `bbox` is `[x, y, width, height]` in original-image pixels. Keep crowd flags and original category IDs for evaluation.

Evaluation ground truth: `data/coco/annotations/instances_val2017_100.json`. Calibration metadata: `instances_train2017_128.json`. Do not evaluate on calibration images. To reproduce the calibration preview, pass `--manifest datasets/coco2017/calibration128.json --output data/coco/preview-calibration20.jpg`.

## Frozen final project holdout

`holdout200.json` lists200 additional val2017 images selected once with seed20261206, excluding all development100 and calibration128 IDs. It includes1438 annotations. JPEGs are in `data/coco/holdout2017/`, labels in `data/coco/annotations/instances_val2017_holdout200.json`. Original COCO licenses and source metadata remain in the subset annotations. Final model selection was frozen before inference on this set; do not resample or tune on its results. This is a project holdout within COCO, not an unseen new domain. See `docs/final-evaluation.md`.
