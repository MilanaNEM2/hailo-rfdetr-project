# Startup progress on 21 November 2026

## Completed locally

- Created an independent local Git repository and a VS Code workspace.
- Created a dedicated Python 3.12 virtual environment and installed CPU ONNX tools. Exact versions are recorded in `requirements-lock-win-py312.txt`.
- Implemented operator inventory with review hints and explicit `NOT_REVIEWED` Hailo status.
- Implemented graph extraction at a named complete tensor frontier and a name-based CPU reference comparison.
- Implemented deterministic local COCO image manifests with SHA-256 hashes and calibration/evaluation role checks.
- Reviewed four related-work/platform examples and wrote a proposed dataset/work plan.

## Verification evidence

`python -m unittest discover -s tests -v`: **8 tests passed**. They cover full/split equivalence, a complete branched frontier, rejection of a missing residual path, detection of corrupted back-stage weights, audit status, reproducible manifests, calibration split rules and missing files.

`python -m hailo_project demo`: **PASS** on a synthetic five-node graph using ONNX Runtime's CPU provider. The split boundary is `features`, shape `[1, 8]`, float32, 32 bytes. Maximum absolute output error in this run: **0.0**. The saved startup report is `experiments/cpu-smoke-result.json`; rerunning generates a new report in `artifacts/demo/validation.json`.

This confirms the starter's extraction and numerical comparison on a small example. It does not establish that RF-DETR can be exported or partitioned, or that any subgraph can compile for Hailo. CPU timings are not accelerator benchmarks.

## Still pending

Physical hardware; agreed team owners; actual COCO downloads; chosen real RF-DETR checkpoint/export; PyTorch-versus-ONNX validation; real operator support review; Hailo compilation and all on-device accuracy/latency/power measurements.

## Team repository

The team created https://github.com/MilanaNEM2/hailo-rfdetr-project. Clone/setup and feature-branch instructions are in the README.
