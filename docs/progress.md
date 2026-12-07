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

Physical hardware; agreed team owners; resolution of real PyTorch-versus-ONNX validation differences; real operator support review; Hailo compilation and all on-device accuracy/latency/power measurements. Full 5,000-image validation remains a later dataset expansion.

## Team repository

The team created https://github.com/MilanaNEM2/hailo-rfdetr-project. Clone/setup and feature-branch instructions are in the README.

## Dataset preparation on 21 November

- Read the current shared SOTA presentation and recorded its actual week-start columns in `docs/readiness-plan.md`.
- Downloaded official COCO detection annotations and 228 selected JPEGs: 100 evaluation images, 128 calibration images, no overlapping IDs.
- Evaluation 100: 719 object annotations across 70 categories. Calibration128: 835 annotations across 74 categories. A 20-image smoke list is included in evaluation 100.
- Saved shared CSV/JSON lists with IDs, paths, source URLs, categories, dimensions and SHA-256 hashes. Local ground-truth subset JSON is ready for a future evaluator.
- Decoded and verified all 228 JPEGs and compared their sizes with annotation metadata. Rendered previews with official ground-truth rectangles.
- Added download/preview scripts and three tests for selection/subset correctness. All **11 tests passed** after the dataset changes.

This is prepared evaluation content, not inference output. No real RF-DETR export, detection accuracy, calibration, HEF compilation or on-device benchmark has been performed.

## Real RF-DETR run on 21 November

Installed an isolated CPU environment and ran pretrained RF-DETR Nano on all 100 evaluation images. AP@[.50:.95] = 0.54513, AP50 = 0.72507; mean CPU predict time = 361.69 ms. Saved predictions, annotated images and machine-readable timing records. No training was needed.

Exported the real static 384x384/batch-1 ONNX graph and inventoried 1422 nodes. Strict raw-output checks passed on two images but failed on a third; query reassignment did not fully eliminate the difference. This issue remains open, and no Hailo support claim follows from the export. See `rfdetr-baseline.md` and `experiments/rfdetr-nano-cpu/`. Earlier sections describe historical milestones.

## Hardware milestone, 5 December 2026

Received Pi 5 16 GB + AI HAT+ 26 TOPS, connected by SSH, installed official hailo-all stack. Firmware/driver/runtime 4.23.0; HAILO8 detected. Ran vendor-precompiled YOLOv8n v2.16.0 HEF on the same 100-image set: AP 0.44023, AP50 0.60566, mean preprocess+infer API+box conversion 12.80596 ms, batch1, two warmups excluded. Temperature 44.4–45.5 C, throttled=0x0. Full evidence and 100 prediction images in `experiments/yolov8n-hailo8/`; setup guide `raspberry-pi.md`. All 14 local tests pass, including new inverse-letterbox/category checks. No RF-DETR HEF compilation or split Hailo inference yet.

## RF-DETR next stage, 6 December 2026

Identified the third-image TopK ranking discontinuity by capturing both runtimes and replaying common indices in PyTorch; common-index raw outputs pass the original tolerances. Full unmodified-model evaluation 100: native AP0.545132138, ONNX AP0.545131688; raw outputs close on90/100. Extracted the real patch Conv front (2nodes) and remainder back (1420nodes); full-versus-split CPU outputs match exactly on 100 images, all200 checks, maxabs0.0. Boundary float32[1,384,24,24],884736bytes. Prepared128 normalized disjoint train images for future calibration; not optimized or quantized. DFC preflight in Ubuntu 24.04 x86_64/Python 3.12 records BLOCKED_DFC_NOT_INSTALLED. No actual parser/HEF compilation was attempted without the SDK. See `rfdetr-onnx-and-split.md`.

## Real compilation and hybrid deployment, 6 December 2026

Installed user-downloaded DFC 3.34 in isolated WSL Ubuntu/Python 3.12; pip check passes. Full ONNX parser fails in transpose-format handling (IndexError). Patch front parses, calibrates with explicitly128 entries and compiles. Final HEF 408484bytes, SHA30afd1ef7126a97866204d9773944489236628ce46effb22a2b1f23936426c21, executes on Pi/HailoRT 4.23. Same-device evaluation 100: CPU AP0.545152025, hybrid AP0.546581348; mean model+decode396.7408/407.3557ms. The prototype works but is 2.68% slower; only a small patch projection is accelerated. Single-image feature quantization and all 100 task outputs saved. No full NPU RF-DETR, optimal partition, randomized timing or power claim. All 17 tests pass. See `dfc-and-hybrid.md`. Earlier blockers below/above are historical.

## Partition search and repeated timing, 6 December 2026

Five prefix candidates were tested across three exact-layout variants. Embeddings compile fails in allocator; normalization prefix parses but remains uncompiled; larger prefixes hit Split/Softmax restrictions. A 12-node first MLP residual block compiles and runs on real Hailo between two CPU parts. Float recomposition is exact on100 images; hardware AP54.577% versus CPU54.515%. Balanced MLP timing402.15/443.49ms shows slowdown. CPU QKV fusion control reduces hybrid to426.10ms but is timing-only. Repeated balanced patch timing404.02/402.99ms has a CI spanning zero, correcting the earlier single-sweep slowdown interpretation. See `partition-search.md` and `experiments/rfdetr-partition-search/`.

## Thread-pool control and first small speedup, 6 December 2026

CPU-only recomposition control found a large default-spinning penalty; disabling active waiting removes the split-vs-simplified mean gap. Combined no-spin plus QKV-disabled CPU parts with the same MLP HEF now complete100 images at AP0.546954375 (CPU0.545152025). Balanced20x3 timing399.84/388.48ms, paired difference-11.36ms,95%CI[-13.26,-8.41]ms. About2.84% reduction, not isolated NPU attribution. No throttling. See `thread-control.md`.

## Isolated Hailo contribution, 6 December 2026

Four-way same-run control,20images x4repeats, cyclic order, all ORT pools no-spin: original389.22ms, rewritten389.35ms, CPU split389.00ms, hybrid377.61ms model-only. Hybrid-vs-identical-CPU-split difference-11.39ms,95%CI[-11.86,-10.82]ms. CPU recomposition checks pass. This isolates a small actual MLP offload benefit on the development workload. Raw320rows and model hashes saved in `experiments/rfdetr-thread-control/hailo-contribution.json`.

## Second MLP individually validated, 6 December 2026

Generalized extraction to select an encoder layer and separate output paths. Layer1 float CPU recomposition exact on100 images,128disjoint train-image features calibrated. HEF1360666bytes compiles and runs.100-image AP0.550812435 versus CPU0.545152025; first-sweep model+decode400.08/391.75ms but p95 worsens403.32/410.99ms. Balanced four-way model-only original391.17ms, rewritten390.84ms, CPU split391.52ms, hybrid379.07ms; isolated savings12.46ms with95%CI[-12.85,-12.15]. Only layer1 is offloaded; combined layer0+layer1 remains future work. See `mlp1-offload.md`.

## Joint two-MLP deployment, 6 December 2026

Extracted CPU attention bridge; five-part float recomposition exact on100 images. Both HEFs execute in one VDevice with explicit sequential activation. Actual joint100-image AP0.546402873 versus CPU0.545152025; mean model+decode400.71/381.35ms. Balanced four-way CPU403.22ms, MLP0-only394.34ms, MLP1-only392.17ms, both387.59ms. Joint-vs-CPU difference-15.63ms,95%CI[-16.53,-14.78]ms, about3.88%; joint beats both single paths. CPU back336ms remains bottleneck. No throttling. Evidence and limits in `dual-mlp.md`.

## Unexpected shutdown and guarded runs, 6 December 2026

Board restarted; cause unknown. Old ABBA batch has only two completed blocks, no final comparison. Added external watchdog for CPU/Hailo sensors, power flags, commanded-fan/RPM mismatch, read failures and20-second chunk deadline;65C project stop limits,45C cooldown target, no automatic restart. Scheduler CLI now starts only one guarded chunk. Direct dual workload requires guard by default.21tests pass; real deadline and one-image two-HEF guarded run validated without deliberate overheating. See `guarded-runs.md`.

## Final selected configuration and 200-image holdout, 6 December 2026

Completed guarded scheduler ABBA: CPU-adjusted round-robin benefit only0.51ms on five development images; retained manual scheduling. Frozen two-MLP model/HEF/code hashes before new-image inference. Prepared200 disjoint new val2017 images,1438 annotations. All20 batches completed. Native PyTorch AP0.536561400; CPU ONNX0.536561371; hybrid0.529829719. Mean model+decode403.887/384.327ms, reduction4.843%; p95417.343/391.770ms. Paired difference-19.56ms, exploratory95%CI[-20.69,-18.46]. Accuracy cost0.673percentage points. Maximum observed CPU57.85C, Hailo40.76C, no current power/throttle flags. Power requirement remains unmeasured because user has no external meter.23tests pass. Final table, predictions, guard telemetry and report in `experiments/final-evaluation/` and `final-evaluation.md`.

## YOLO baseline, dense accounting and operator matrix, 7 December 2026

Connected Pi by known IPv6 because mDNS resolution failed; no network settings changed. Vendor YOLOv8n processed the same200holdout images in four guarded50-image batches. AP0.437947727, AP500.585745077, mean API+decode9.4385ms, p9514.5499ms; adding letterbox gives12.2725ms mean/17.9118ms p95. Different native resolution640 vs RF-DETR384 is explicit. Dense count covers all140 Conv/MatMul/Gemm nodes in the output-reachable1422-node graph; two selected MLPs are2.73678336/31.753568256GFLOPs under2operations/MAC,8.6188215%. Other operator work excluded. Evidence matrix covers40types; GridSample/TopK remain not isolated, and Split/Softmax conclusions are graph-specific.27tests pass. Power remains unmeasured.

## CPU remainder acceleration candidate, 7 December 2026

Profiled actual CPU back after both Hailo outputs: remaining MLP linear kernels about128.65ms in the diagnostic profile. Kept attention/head float32 and dynamically quantized only20 CPU fc1/fc2 MatMul nodes across encoder layers2..11;69 other constant MatMul weight tensors retain exact values/dtypes. Same-run dev100 float-hybrid AP0.546402873 versus candidate0.544950316; mean model+decode385.1055/304.7794ms, reduction20.858%; p95395.3223/310.8424ms. Paired difference-80.33ms,95%CI[-81.52,-79.24]ms. Max CPU54C/Hailo39C. Existing final200 model/config/results unchanged. Candidate needs independent final validation before promotion. Source/HEF hashes, raw predictions, profile and guarded timing saved.
