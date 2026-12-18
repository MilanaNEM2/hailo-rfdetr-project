# RF-DETR on Hailo-8 AI HAT+

TalTech project: Rain Parve, Milana Koloskova, Reimo Rämman. Supervisor: Roman Karpenko.

Deploy pretrained RF-DETR Nano partly on Hailo-8 and partly on the Raspberry Pi CPU. Evaluate correctness, accuracy and latency, and compare the deployment with vendor YOLOv8n.

## Final results

Raspberry Pi 5 + Hailo-8 AI HAT+ 26 TOPS. Two encoder MLP residual blocks run on Hailo; CPU pre/attention bridge/back use four ORT threads, spinning disabled and manual sequential scheduling.

Frozen evaluation: **200 held-out images, 1438 annotations**, batch 1, RF-DETR input 384 x 384.

| Configuration | mAP@[.50:.95] | Mean latency | p95 |
|---|---:|---:|---:|
| RF-DETR CPU float | 53.656% | 403.89 ms | 417.34 ms |
| RF-DETR CPU + Hailo | 52.983% | 384.33 ms | 391.77 ms |
| Vendor YOLOv8n HEF, 640 x 640 | 43.795% | 9.44 ms | 14.55 ms |

Latency includes model execution and box decoding; image preprocessing, file IO and warmups are excluded. Hybrid RF-DETR reduces mean latency by **4.84%**, with a **0.673 percentage-point AP loss**. YOLO uses a different architecture, resolution and precision: this is a deployment comparison, not an isolated accelerator speedup.

A separate **100-image development** CPU MLP INT8 experiment reduced hybrid latency from 385.11 to 304.78 ms with AP 54.640% to 54.495%. It still needs independent validation and does not replace the frozen 200-image result. Whole-board power and energy are **not measured** because an external meter is unavailable.

## Report, presentation and evidence

- [Initial Word report draft, 7 December](output/report/RF_DETR_Hailo_Project_Report.docx).
- [Initial TalTech presentation draft, 7 December](output/presentation/RF_DETR_Hailo_TalTech_8min_plus_demo.pptx). English speech is in speaker notes. The team edited the report and presentation afterwards; these local snapshots are not the final submitted versions.
- [Team-edited online presentation](https://docs.google.com/presentation/d/1KYu7KKlu37gm334LLPyfaI7OrOg-S6G68pow1enPYy0/edit).
- [Final evaluation and reproduction](docs/final-evaluation.md).
- [Measurement CSV](experiments/final-evaluation/measurements.csv), [frozen configuration](experiments/final-evaluation/frozen-config.json), [prediction preview](experiments/final-evaluation/predictions-preview.jpg).
- [YOLO comparison](docs/yolo-holdout-comparison.md) and [raw YOLO evidence](experiments/yolov8n-holdout200/).
- [FLOP accounting](docs/flops-accounting.md), [operator evidence](docs/operator-support.md), [CPU INT8 experiment](docs/cpu-mlp-int8.md).

Final Word and PowerPoint copies are also saved in the laptop's Downloads folder.

## Open and run

Open `hailo-rfdetr.code-workspace` in VS Code. This folder is an independent Git repository; keep lab files outside it.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock-win-py312.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m hailo_project demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

This setup runs the CPU ONNX split smoke demo, not the complete RF-DETR/Hailo environment. Use the separate [RF-DETR setup](docs/rfdetr-baseline.md) and [Pi/Hailo setup](docs/raspberry-pi.md) for actual model execution. The starter lock above is for Windows/Python 3.12; it is not the hardware environment lock.

For the completed holdout, follow [final-evaluation.md](docs/final-evaluation.md) and [guarded-runs.md](docs/guarded-runs.md). Verify frozen model hashes before running `scripts/run_final_holdout.py` on the Pi. Keep the existing temperature and workload guards enabled.

## Project map

| Folder | Contents |
|---|---|
| `src/hailo_project/` | ONNX audit, explicit graph split, numerical validation and manifests |
| `scripts/` | Dataset preparation, export, compilation, inference and result summaries |
| `tests/` | CPU tooling and dataset checks |
| `data/`, `datasets/coco2017/` | Shared selected images, labels, fixed manifests and dataset instructions |
| `experiments/` | Recorded predictions, measurements, logs and evidence used in the report |
| `models/` | Local model binaries; excluded from Git |
| `artifacts/` | Local generated models, compilation artifacts and retained source materials; excluded from Git |
| `docs/` | Technical methods, limitations and reproduction instructions |
| `output/` | Final Word report and PowerPoint presentation |

Additional methods: [ONNX validation](docs/rfdetr-onnx-and-split.md), [DFC and first hybrid](docs/dfc-and-hybrid.md), [partition search](docs/partition-search.md), [thread controls](docs/thread-control.md), [second MLP](docs/mlp1-offload.md), [two-MLP pipeline](docs/dual-mlp.md), [power measurement procedure](docs/power-measurement.md).

## Team workflow

Shared repository: https://github.com/MilanaNEM2/hailo-rfdetr-project

```powershell
git clone https://github.com/MilanaNEM2/hailo-rfdetr-project.git
cd hailo-rfdetr-project
code hailo-rfdetr.code-workspace
git switch -c feature/describe-your-task
# Make changes, then stage only relevant files.
git add <changed-files>
git commit -m "Describe the change"
git push -u origin feature/describe-your-task
```

Open a pull request and ask a teammate to review it. Before the next task, return to `main` and use `git pull --ff-only`. Keep full datasets, weights, credentials and machine-specific files out of Git. External code and datasets retain their licenses.

## Remaining work

1. Review the report and speaker notes; fill in the three author placeholders and team contributions.
2. Rehearse the talk and recorded-image demo.
3. If pursuing further measurements, validate CPU INT8 independently with a matched CPU control. Measure whole-board power only when suitable instrumentation is available.
