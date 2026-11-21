# Work plan while hardware is unavailable

Updated 21 November 2026. Raspberry Pi 5 + AI HAT+ has not been received. The original dates are not evidence of completed hardware tasks; revise the Gantt with the supervisor rather than backfilling results.

## Proposed workstreams, owners to be agreed

| Workstream | Owner | First reviewable deliverable | Dependency |
|---|---|---|---|
| Dataset and related work | TBD: Rain / Milana / Reimo | COCO protocol, chosen image IDs, one split-detector comparison | PC only |
| Export and graph audit | TBD: Rain / Milana / Reimo | Reproducible RF-DETR ONNX export, operator inventory | Python environment + checkpoint |
| Baseline and toolchain | TBD: Rain / Milana / Reimo | YOLOv8n export recipe; hardware/software version checklist | PC first; DFC Linux host and Pi later |
| Float split validation | Shared, nominate reviewer | Full/split outputs matching at one real candidate boundary | Export and complete tensor frontier |
| Hardware benchmarks | TBD after delivery | YOLO reference, then real Hailo attempt logs | Physical board + compatible Hailo tools |

This is a proposal, not an assignment made on behalf of teammates. Add an agreed name to every Gantt task and nominate a reviewer. Begin with parallel workstreams rather than assigning one person all documentation or all hardware work.

## First milestones

1. **Repository sanity:** everyone runs the CPU demo and tests. Record Python/dependency versions.
2. **Literature decision:** present the R-CNN split paper and OpenVINO comparison; explain the differences from Hailo. EASTER is a transformer-specific supporting example.
3. **Dataset decision:** agree COCO 2017, calibration/evaluation separation, subset size and category mapping.
4. **Real export:** choose one explicit RF-DETR variant/checkpoint. Export on CPU if supported by that release; do not switch model variants silently.
5. **Graph evidence:** list operations, identify uncertain nodes and candidate cuts. Compare full ONNX against the PyTorch reference before trusting an ONNX split.
6. **Hardware handover:** confirm Pi, AI HAT+ 26 TOPS/Hailo-8, power/cooling/storage and a suitable Linux compile host. Record actual DFC/HailoRT/firmware/OS versions and their compatibility; do not install an assumed version set blindly.

## Attempt logging

Use `experiments/attempts.csv` for real attempts, including failures. Keep generated logs under `artifacts/` and attach selected evidence to reports/PRs. Record run date, commit, model/checkpoint hash, stage, machine/provider, dataset manifest, command, result and log path. CPU synthetic tests must be labelled CPU synthetic tests.

Hardware-only work still pending: running the precompiled HEF baseline, on-device validation of our own YOLO HEF, PCIe timings, INT8 device accuracy, power measurement and real camera demo. Hailo parsing/optimisation/compilation can be performed before receiving the Pi if a suitable x86_64 Linux host and compatible DFC access are available. See `readiness-plan.md` for the original Gantt dates and immediate priorities.
