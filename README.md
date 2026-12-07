# RF-DETR on Hailo-8 AI HAT+

TalTech project: Rain Parve, Milana Koloskova, Reimo Rämman. Supervisor: Roman Karpenko.

Investigate which RF-DETR computations can run on Hailo-8 and which must remain on the Raspberry Pi CPU. Compare correctness, latency, accuracy and power against YOLOv8n. A reproducible compilation limitation is a useful outcome.

## Current status

Hardware is received and verified: Raspberry Pi 5 + Hailo-8 AI HAT+ 26 TOPS. The selected RF-DETR Nano configuration runs encoder MLP0 and MLP1 on Hailo with CPU pre/attention bridge/back, manual scheduling and four ORT threads.

**Final project holdout: 200 new images, 1438 annotations.** CPU/hybrid mAP is **53.656% / 52.983%**. Mean model + decoding is **403.89 / 384.33 ms**, a **4.84% latency reduction** with a **0.673 percentage-point AP loss**. p95 is **417.34 / 391.77 ms**. Native PyTorch and CPU ONNX AP agree to about3e-8 on the same images. Preprocessing and file IO are outside these timing numbers.

[Final report](docs/final-evaluation.md) · [Measurement table](experiments/final-evaluation/measurements.csv) · [Predictions](experiments/final-evaluation/predictions-preview.jpg) · [Frozen configuration](experiments/final-evaluation/frozen-config.json).

Whole-board power and energy are **not measured**; the required external meter is unavailable. [Measurement procedure](docs/power-measurement.md). Historical development results below use other subsets/protocols and must not be mixed with the final holdout.

## Baseline and operator analysis (7 December)

On the same200-image holdout, vendor YOLOv8n at640x640 achieves **43.79% mAP**, **9.44ms** mean model/API+decoding and **14.55ms p95**. Its letterbox-inclusive mean is12.27ms. RF-DETR uses384x384; compare native deployment tradeoffs, not an isolated cross-model acceleration factor. [YOLO comparison](docs/yolo-holdout-comparison.md), [raw results](experiments/yolov8n-holdout200/).

The selected two MLPs account for **2.7368 /31.7536 dense-equivalent GFLOPs, or8.6188%**, using Conv/MatMul/Gemm and2operations/MAC. This excludes normalization/nonlinear/index/memory work. [FLOP accounting](docs/flops-accounting.md). The [operator evidence matrix](docs/operator-support.md) covers40 operator types and separates actual compiled subgraphs, graph-specific failures and untested cases.

## Optional development acceleration: CPU MLP INT8

A separate opt-in mode dynamically quantizes20 linear layers in the remaining CPU MLPs while keeping both Hailo HEFs unchanged. On the100-image development set, paired mean model+decode drops **385.11 ->304.78ms (20.86%)**, p95 **395.32 ->310.84ms**, and mAP **54.640 ->54.495%**. This is a development candidate, not an update to the frozen200-image final result. [Method, limits and commands](docs/cpu-mlp-int8.md), [raw results](experiments/cpu-mlp-int8/).

## Open in VS Code

Open `hailo-rfdetr.code-workspace` (File > Open Workspace from File). This is an independent Git repository inside the existing lab workspace. Use only this folder for this project. It can later be moved as a whole, including its `.git` directory.

Python 3.10–3.13 is supported by the starter project; local verification uses Python 3.12. Create a fresh environment rather than reusing a lab environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m hailo_project demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For the verified Windows/Python 3.12 dependency versions, install `requirements-lock-win-py312.txt` before `pip install -e .`. The lock records this starter's CPU tooling only, not a tested RF-DETR/PyTorch/Hailo environment.

The demo creates a full ONNX model, cuts it at `features`, executes both pieces on the CPU, and compares outputs against the full graph. Look in `artifacts/demo/validation.json`, `split/contract.json`, and `audit/operators.csv`. Timings are local CPU smoke measurements only. The VS Code task **Run CPU split demo** runs the same command. On Linux select `.venv/bin/python` as the interpreter.

## Work with an actual exported graph

```powershell
.\.venv\Scripts\python.exe -m hailo_project audit models/rfdetr.onnx --output-dir artifacts/rfdetr-audit
.\.venv\Scripts\python.exe -m hailo_project split models/rfdetr.onnx --boundary TENSOR_NAME OTHER_SKIP_TENSOR --output-dir artifacts/rfdetr-split
.\.venv\Scripts\python.exe -m hailo_project validate --full models/rfdetr.onnx --front artifacts/rfdetr-split/front.onnx --back artifacts/rfdetr-split/back.onnx --inputs data/reference_inputs.npz --output artifacts/rfdetr-validation.json
```

Replace tensor names with real names from the inventory. An NPZ input archive must contain the exact model input names and already-preprocessed arrays. Do not feed raw JPEG bytes to an ONNX tensor input. Match the chosen RF-DETR export's resize, normalization, layout, dtype and input dimensions.

The splitter requires a **complete frontier**, including skip connections. It rejects incomplete boundaries and control-flow/local-function exports. It is an initial graph tool, not a general compiler or automatic Hailo partitioner. Shape inference can fail for complex/custom operators; retain the failure and inspect the export. All operator-support entries remain `NOT_REVIEWED` until checked against the actual Hailo toolchain.

## Next steps

1. Agree on team owners and the actual hardware delivery date in [the work plan](docs/work-plan.md).
2. Review the [dataset protocol](docs/dataset.md). A local 100-image evaluation set and 128-image calibration set are prepared; teammates can reproduce them using `python scripts/prepare_coco.py`.
3. Choose one RF-DETR variant/checkpoint and freeze the export environment. Follow [RF-DETR's official export guide](https://rfdetr.roboflow.com/latest/exports/basics/); save the exact command, package version, checkpoint checksum and resulting filenames. This repository does not install PyTorch or download weights automatically.
4. Run the operator audit on that actual ONNX artifact; first validate its full CPU output against PyTorch, then validate any split against the full ONNX graph.
5. Once hardware arrives: validate precompiled YOLOv8n, reproduce its compile, then attempt RF-DETR parsing/partition compilation on an x86_64 Linux host and execution through HailoRT on the Pi.

## Repository map

| Path | Purpose |
|---|---|
| `src/hailo_project/` | ONNX inventory, explicit split, numerical validation, manifests |
| `tests/` | CPU integration tests, residual boundaries and dataset checks |
| `docs/related-work.md` | Verified analogues and what transfers to our project |
| `docs/dataset.md` | COCO selection, calibration/evaluation separation |
| `docs/work-plan.md` | Proposed responsibilities, dependencies and first milestones |
| `docs/progress.md` | What has actually been implemented and verified |
| `docs/readiness-plan.md` | Original Gantt dates and work possible without the Pi/HAT |
| `datasets/coco2017/` | Fixed evaluation/calibration image lists and reproduction instructions |
| `scripts/prepare_coco.py` | Download selected JPEGs and official ground truth |
| `experiments/attempts.csv` | Real attempt log; do not invent hardware runs |
| `data/`, `models/`, `artifacts/` | Local large files and generated results, ignored by Git |

## Team Git workflow

Shared repository: https://github.com/MilanaNEM2/hailo-rfdetr-project. Teammates must accept the repository invitation before cloning if access is private.

```powershell
git clone https://github.com/MilanaNEM2/hailo-rfdetr-project.git
cd hailo-rfdetr-project
code hailo-rfdetr.code-workspace
```

After creating the Python environment using the commands above, create a branch for each task:

```powershell
git switch -c feature/describe-your-task
# Make and test your changes, then stage only the relevant files.
git add <changed-files>
git commit -m "Describe the change"
git push -u origin feature/describe-your-task
```

Open a pull request on GitHub and ask a teammate to review it before merging into `main`. Before starting the next task, return to `main` and run `git pull --ff-only`.

The fixed 228-image COCO starter set and recorded baseline predictions are included in Git. Keep full datasets, model weights, tokens and machine-specific paths out of Git. Choose a project code license with the team before public release; external code and datasets retain their own licenses. No third-party source code has been copied into this starter.

## Real RF-DETR CPU baseline

RF-DETR Nano has now processed the fixed 100-image COCO set. Setup, recorded metrics and export limitations: [docs/rfdetr-baseline.md](docs/rfdetr-baseline.md). In VS Code, use **Terminal > Run Task > Run RF-DETR Nano (20 images)** to repeat a small run after installing its separate environment.

The fixed test/calibration images and labels arrive with `git clone` / `git pull --ff-only`. View the [recorded prediction contact sheet](experiments/rfdetr-nano-cpu/predictions-preview.jpg), [all annotated images](experiments/rfdetr-nano-cpu/annotated/) and [dataset guide](datasets/coco2017/README.md). Treat these as a shared frozen snapshot; save new runs to `artifacts/` and submit code changes through feature branches.

## Raspberry Pi + Hailo-8 hardware run

Hardware is now received and verified. YOLOv8n ran on all 100 fixed images on Pi + Hailo-8: AP@[.50:.95] 44.02%, AP50 60.57%, mean decoded-image processing 12.81 ms. Setup and interpretation: [docs/raspberry-pi.md](docs/raspberry-pi.md). [Prediction preview](experiments/yolov8n-hailo8/predictions-preview.jpg). This vendor-precompiled YOLO run does not establish RF-DETR deployment or a controlled speedup versus laptop RF-DETR.

## RF-DETR ONNX and split progress (6 December)

[Diagnosis and reproduction](docs/rfdetr-onnx-and-split.md): the third-image mismatch is caused by an encoder TopK rank swap. Unmodified native/ONNX AP on 100 images differs by only 4.50e-7, although strict raw equality fails on10. A real patch-projection/front + remainder/back split matches full ONNX exactly on 100 images (200 checks), with an864KiB float boundary. Calibration inputs are prepared separately. That initial compiler blocker is resolved; actual compilation and hardware results follow below. [Reports and ONNX preview](experiments/rfdetr-onnx-validation/).

## Real RF-DETR Hailo + CPU prototype

DFC 3.34 is installed and the patch front now parses, quantizes on128 train images and compiles to HEF. On the Pi, both full CPU and real Hailo-front/CPU-back processed100 images: AP54.515%/54.658%, mean model+decode396.74/407.36ms. The first sweep was 2.68% slower, but balanced repeated timing finds no reliable difference; preprocessing is excluded in both timings. [Build and interpretation](docs/dfc-and-hybrid.md), [hybrid preview](experiments/rfdetr-hybrid-pi/predictions-preview.jpg). The full-model DFC parser fails with an internal IndexError; that is recorded separately.

## Partition search and timing controls

A second real CPU/Hailo/CPU prototype moves the first MLP residual block to Hailo. All100 images complete: AP54.577%, CPU54.515%; it is currently slower. Balanced repeated patch timing finds no reliable speed difference. [Methods, limitations and reproduction](docs/partition-search.md), [recorded evidence](experiments/rfdetr-partition-search/), [MLP predictions](experiments/rfdetr-partition-search/rfdetr-mlp0-pi/predictions-preview.jpg).

## Earlier thread control and small measured speedup

Allowing inactive ORT pools to sleep and disabling CPU QKV fusion gives 100-image AP54.695% versus CPU54.515%. Balanced repeated model+decode timing: CPU399.84ms, hybrid388.48ms, about2.84% less time; paired95% CI excludes zero. This is the combined configuration, not isolated NPU benefit. [Methods and reproduction](docs/thread-control.md), [results](experiments/rfdetr-thread-control/). Earlier slower runs remain as historical controls.

Four-way follow-up now isolates the offload benefit: model-only means originalCPU389.22ms, rewrittenCPU389.35ms, CPU split389.00ms, hybrid377.61ms. Hybrid is11.39ms faster than the same CPU split, with exploratory95%CI[-11.86,-10.82]ms. See the follow-up in [thread controls](docs/thread-control.md).

## Second MLP individually validated

Encoder layer1 now also compiles and runs on Hailo. Its100-image AP is55.081% versus CPU54.515%; balanced model-only timing391.17/379.07ms, about3.09% less time. First-sweep p95 worsens despite a better mean. This offloads only layer1; both blocks together are not yet validated. [Methods and reproduction](docs/mlp1-offload.md), [results](experiments/rfdetr-mlp1/).

## Earlier two-MLP development measurement

Both first encoder MLPs now run on Hailo with CPU attention between them. Joint100-image AP54.640% versus CPU54.515%. Balanced same-run model+decode means: CPU403.22ms, MLP0-only394.34ms, MLP1-only392.17ms, both387.59ms. About3.88% less time than CPU; both also beat each single-block path. [Methods and reproduction](docs/dual-mlp.md), [results](experiments/rfdetr-dual-mlp/), [prediction preview](experiments/rfdetr-dual-mlp/hardware/predictions-preview.jpg).

## Current run policy after unexpected shutdown

Use [short guarded chunks](docs/guarded-runs.md): CPU and Hailo temperature monitoring,65C stop limits,20-second workload cap and cooling breaks. Scheduler comparison now runs one chunk at a time; direct unguarded dual runs are disabled by default. The earlier scheduler batch was interrupted, so no completed scheduler speed comparison is claimed.
