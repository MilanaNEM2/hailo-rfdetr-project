# Same-holdout detector comparison

All200 frozen COCO holdout images, identical manifest hash and Raspberry Pi5/Hailo-8. Whole-set COCO AP is evaluated once from merged predictions. YOLO uses vendor Model Zoo v2.16.0 HEF,640x640 RGB letterbox; RF-DETR uses384x384 tensor resize/normalization and the previously frozen two-MLP partition. This compares different deployed detectors at their native HEF/export resolutions, not an isolated RF-DETR acceleration or equal-resolution experiment.

| Model | Resolution | mAP@[.50:.95] | Mean model/API + decoding | p95 |
|---|---|---:|---:|---:|
| RF-DETR CPU | 384x384 | 53.6561% | 403.89ms | 417.34ms |
| RF-DETR two-MLP hybrid | 384x384 | 52.9830% | 384.33ms | 391.77ms |
| YOLOv8n vendor HEF | 640x640 | 43.7948% | 9.44ms | 14.55ms |

Common timing category excludes image preparation, file IO, drawing, model loading and warmups. YOLO infer API includes transfers, runtime and NMS; RF-DETR model path includes the CPU parts and Hailo calls. They are not pure NPU times. RF-DETR timing comes from ten-image batches and YOLO from fifty-image batches; guard controls, two warmups/mode/batch, hardware and holdout are documented, but the measurements were not interleaved as one same-time speed experiment.

YOLO letterbox preprocessing separately averages 2.83ms; its decoded-RGB-to-detections total averages 12.27ms, p95 17.91ms. No equivalent Pi RF-DETR preparation time was measured here; do not compare this YOLO total with a claimed full RF-DETR end-to-end total.

YOLO AP50:58.5745%; AP75:48.3122%. NMS score threshold0.001, IoU0.7,80 official sparse COCO category IDs. Four guarded50-image batches completed. Maximum observed CPU35.85C and Hailo32.97C. Power remains unmeasured.

Evidence: `experiments/yolov8n-holdout200/` contains full predictions, per-image timings, guard telemetry, HEF hash, merged metrics, comparison CSV and prediction preview. This is the vendor-precompiled baseline, not a claim that the team compiled YOLO.

Reproduce on Pi: `.venv-hailo/bin/python scripts/run_yolo_holdout.py`. Existing directories require review; they are not overwritten. Merge on laptop with `scripts/summarize_yolo_holdout.py`. Render with `scripts/render_coco_preview.py` using the holdout200 manifest.
