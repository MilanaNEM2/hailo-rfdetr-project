# Readiness plan against the SOTA presentation

Reviewed 21 November 2026. Source: [team presentation, slide 9](https://docs.google.com/presentation/d/18FHxBBfBdMc3lVeZYtVOdz9WeRDMP9mA/edit). The Drive file is an Office PPTX, not a native Google Slides document. Week labels below are **week-start columns**, not confirmed submission deadlines. Its status colours were last edited in November and must not be treated as evidence of today's progress.

## Original schedule and dependencies

| Task | Week-start columns in the slide | What can happen without the Pi/HAT |
|---|---|---|
| SOTA + Hailo documentation | 19, 26 Oct | Review sources, compare split approaches, record evidence |
| Hailo development environment | 2, 9 Nov | Prepare an x86_64 Linux compile host, obtain compatible DFC/tools; Pi configuration waits |
| YOLOv8n baseline | 2, 9 Nov | Run a CPU float reference; on-device HEF speed/power waits |
| YOLOv8n ONNX → HEF | 9, 16 Nov | Export and, if DFC access is available, compile offline; device validation waits |
| RF-DETR export and graph analysis | 16, 23 Nov | Choose checkpoint, export ONNX, compare with PyTorch, inspect graph |
| RF-DETR operator audit | 16, 23 Nov | Inventory operations, attributes/shapes, predict compiler failures |
| RF-DETR parse / compile attempt | 23, 30 Nov | Possible on a suitable Linux host with DFC; not dependent on having the Pi |
| Partition and compile supported part | 30 Nov, 7 Dec | Select cuts and validate float pieces on CPU; DFC can compile offline |
| Quantisation and validation | 30 Nov, 7, 14 Dec | Prepare calibration data; tool-based quantised emulation if available; real device results wait |
| Final presentation/report | 7, 14 Dec | Maintain report, reproducible failures and raw evidence throughout |

As of 21 November, the immediate focus is **real RF-DETR export + audit**, alongside dataset preparation. Missing hardware blocks device measurements, not every compilation step. The Windows CPU environment in this repository is not the Hailo Linux compiler environment.

## Next concrete deliverables

1. **Dataset package:** fixed evaluation100 and calibration128 lists, image hashes, COCO ground truth, disjoint IDs. A 20-image smoke list is part of evaluation100. This is a proposed starter size, not a vendor requirement or a final benchmark.
2. **Model selection record:** exact RF-DETR variant, pretrained checkpoint, SHA-256, package version, export input size and opset. Use the same checkpoint throughout the full/split comparison.
3. **Float reference:** run the selected model on a few fixed images on the PC; store predictions and preprocessing parameters. No need to train a custom detector initially.
4. **Real ONNX audit:** run the existing inventory tool on the actual export. Mark uncertain operations as unverified. The existing toy-graph PASS does not satisfy this milestone.
5. **Export equivalence:** compare PyTorch and full ONNX outputs with consistent decoding, then compare full/split ONNX. Raw logits are not final COCO predictions.
6. **Compile readiness:** confirm access to DFC and compatible Linux host/tool versions with the supervisor. Record failures separately at parse, optimise, compile and run stages.
7. **Team owners:** agree an owner and reviewer for data, model/export, and toolchain/benchmarks, then add names to the Gantt. Existing `TBD` fields intentionally avoid inventing assignments.

## After delivery

Check the device and run known-good YOLOv8n HEF; then validate an independently compiled YOLO HEF before interpreting RF-DETR failures. Measure NPU/CPU/transfer/end-to-end latency and power only on the real target. Record model/data/software versions and keep calibration data separate from final evaluation. A live-camera demo is useful after the fixed-image pipeline is correct.
