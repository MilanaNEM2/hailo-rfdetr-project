# Experimental CPU MLP INT8 acceleration, 7 December 2026

A working experimental mode accelerates the remaining CPU part while keeping both Hailo HEFs unchanged. This is a development result on the original100-image set, not a replacement for the frozen200-image final evaluation.

## What the profile showed

A separate guarded three-image diagnostic of the actual CPU back after both NPU outputs attributed about128.64ms to remaining encoder MLP linear kernels. Gemm dominated the operator profile. Profiling adds overhead and includes cold calls; those diagnostic times are not used as the timing baseline below. Raw ORT events and per-node aggregates are saved in `profile/`.

## One bounded precision change

Only fc1/fc2 MatMul nodes of encoder layers2..11 are dynamically quantized:20 linear nodes across10 CPU MLPs. Constant weights use signed INT8 per output channel and activation quantization is dynamic UINT8. LayerNorm/GELU, attention and detector-head operations remain float32 in the CPU back. The two existing NPU MLPs, CPU pre and attention bridge remain unchanged.

The preparation check verifies20 MatMulInteger nodes and identical values/dtypes for69 other constant MatMul weight tensors. No evaluation images are used to calibrate weights; activation scaling is part of each inference. Model file size changes from91.52MB to56.27MB; this is file size, not measured process RSS.

## Same-run paired development results

Both modes run on the Pi with four ORT threads, spinning disabled, identical Hailo scheduling and data. Two warmups/mode/batch are excluded. Execution order alternates by image;100 distinct development images, one prediction set per mode. COCO AP is evaluated once over merged predictions. Model+decoding latency excludes image preparation, IO, loading and temperature-control waits.

| Metric | Existing hybrid, float CPU back | Experimental CPU MLP INT8 |
|---|---:|---:|
| mAP@[.50:.95] | 54.6403% | 54.4950% |
| AP50 | 73.0373% | 72.8728% |
| AP75 | 61.0330% | 59.9718% |
| Mean model+decoding | 385.11ms | 304.78ms |
| p95 model+decoding | 395.32ms | 310.84ms |
| Mean CPU back | 336.94ms | 256.87ms |

Latency reduction is **20.86%**, with paired difference-80.33ms and exploratory image-bootstrap95%CI[-81.52,-79.24]ms. Additional mAP cost is **0.1453 percentage points** on this development set. AP75 drops more than the headline mAP, so the result does not mean every quality metric is preserved.

Maximum observed CPU54.0C and Hailo39.0C. All guarded batches completed. Power and energy remain unmeasured. This is a CPU precision optimization; it does not increase the fraction moved to the NPU or isolate an additional Hailo speedup. It also does not establish that this beats an all-CPU model with the same precision policy, which would require its own matched control.

## How to reproduce or try it

On the laptop ONNX environment:

```text
scripts/prepare_cpu_mlp_int8.py
```

Copy `models/rfdetr-cpu-int8/back.onnx` and the experimental scripts to Pi preserving paths. Keep the existing final models and configuration unchanged. A small opt-in comparison on Pi is:

```bash
.venv-hailo/bin/python scripts/guarded_run.py --output-dir artifacts/my-int8-guard -- .venv-hailo/bin/python scripts/experiment_cpu_back.py --phase accuracy --limit 3 --output-dir artifacts/my-int8-run
```

For the recorded full development comparison, use `scripts/run_cpu_back_accuracy.py` on Pi and `scripts/summarize_cpu_int8.py` in the reporting environment. Existing evidence is not silently overwritten. Raw predictions,200 timing rows, per-batch guard logs, model hashes and preparation policy are in `experiments/cpu-mlp-int8/`.

The unchanged float CPU-back baseline exactly reproduces the earlier development AP. Historical Windows CRLF versus Git/Linux LF manifest byte hashes are checked against the Git blob and semantic JSON equality, not ignored. The source and candidate ONNX hashes are recorded in every batch. Both Hailo hashes match the frozen final configuration.

## Adoption boundary

The established200-image final report and default runner stay unchanged. This candidate was selected and evaluated on development data. If it is promoted, freeze this precision policy and validate it on a separate final set before replacing headline results. Do not mix the100-image numbers here with the previous200-image table or tune precision against that table.
