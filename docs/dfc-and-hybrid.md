# DFC installation and real RF-DETR Hailo/CPU prototype

## Build environment

On 6 December 2026 the team downloaded the official Linux x86_64 DFC 3.34.0 wheel
from Hailo Developer Zone. Its SHA-256 is recorded in
`experiments/rfdetr-dfc/installer.json`. The installer is not redistributed.

Installed separately in WSL2 `IAS0360-Lab`, Ubuntu 24.04, Python 3.12.3, at
`/opt/hailo-dfc-3.34`. `pip check` reports no broken requirements. This environment
uses the SDK's NumPy 1.26.4 / TensorFlow 2.18 pins; the Windows RF-DETR environment
and Pi's APT Hailo environment remain separate.

The bundled SDK checker requires 16 GB RAM (32 GB recommended), but this WSL sees
about 6.4 GiB. The small-front build succeeded; this is an exploratory run below
the documented RAM minimum, not a fully compliant build host. No supported NVIDIA
GPU is available, so optimization level 0/compression 0 was chosen explicitly.
It is a minimal quantization baseline, not an accuracy-optimized production build.

## Actual compiler results

The original full RF-DETR ONNX fails during parsing in DFC 3.34.0 with
`IndexError: list index out of range`, in `is_transpose_before_conv3d` while
updating ONNX formats. DFC also tried ONNX simplification before failing. This
records a tool/parser failure for this exact export; it is not proof that all
RF-DETR variants or operator rewrites are unsupported by the hardware.

The extracted first patch-convolution front **parses, quantizes and compiles**.
DFC lowers the stride16/kernel16 patch projection into SpaceToDepth plus a
1x1 convolution, keeping an NHWC 384×384×3 input and 24×24×384 output.

Calibration is the frozen train2017 selection, already normalized RGB float32,
disjoint from evaluation 100. The first SDK attempt used its default 64 entries;
the final recorded build explicitly sets `calibset_size=128,batch_size=1` and
the log confirms **128 entries**. No second normalization is added. DFC notes
that host float input needs runtime quantization. No QAT or model retraining ran.

Final HEF: 408484bytes, SHA-256
`30afd1ef7126a97866204d9773944489236628ce46effb22a2b1f23936426c21`.
Only this final 128-entry build is used for the accuracy comparison. An earlier
64-entry HEF was used solely for an initial random-input loader smoke test.

## Real execution contract

The Pi runs HailoRT/driver/firmware4.23.0. Actual runtime tests, rather than a
version-number assumption, establish whether this HEF loads. The split path is:

1. Identical preprocessed NCHW float evaluation tensor, made on the laptop using
   the original RF-DETR preprocessing. The Pi verifies the shared input-file hash.
2. CPU transposes it to NHWC; HailoRT quantizes the float input for the HEF.
3. Hailo-8 executes the patch front; HailoRT dequantizes the result to float NHWC.
   User-buffer format is explicitly NHWC (the device's native output is FCR).
4. CPU transposes to NCHW `[1,384,24,24]` and runs the unchanged ONNX back graph
   in ONNX Runtime. NumPy decodes sigmoid/top300/cxcywh predictions using the
   checkpoint-verified sparse COCO map.

This is the real RF-DETR model split, but only its patch projection runs on NPU.
Most transformer computation remains on CPU. The full ONNX CPU reference uses
the same Pi, four threads, inputs, decoder and labels. Two warmups per path are
excluded. CPU always precedes hybrid per image, so timing is exploratory rather
than a randomized controlled benchmark.

Timing starts from an already resized/normalized tensor; it excludes JPEG reading,
image preprocessing, rendering, disk writes and loading. Hybrid timing includes
layout conversion, host quantization, PCIe/HailoRT, dequantization and CPU back.
Do not compare this scope directly to earlier laptop or YOLO pipeline timings.

## Reproduce

Build in the isolated WSL DFC environment after preparing the split/calibration:

```bash
source /opt/hailo-dfc-3.34/bin/activate
python scripts/hailo_parse.py
OMP_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 python scripts/build_hailo_front.py
```

Prepare exact evaluation tensors in the Windows RF-DETR environment:

```powershell
.\.venv-rfdetr\Scripts\python.exe scripts/prepare_rfdetr_eval_inputs.py
```

On the Pi, use the existing `.venv-hailo` with ONNX Runtime 1.32.0 additionally
installed. Transfer full/back ONNX files, the final HEF to
`models/rfdetr-patch-front.hef`, and the exact evaluation NPY/metadata to
`artifacts/rfdetr-eval-inputs/`. These large files remain local/ignored; regenerate
them with the recorded scripts rather than putting the SDK or weights in Git.

```bash
.venv-hailo/bin/python scripts/run_rfdetr_hybrid.py --limit 100
```

Results and the final quantitative interpretation are recorded in the accompanying
experiment report. Power is not measured. Next work should target a larger
compiler-supported prefix and include transfer/layout costs, rather than claiming
that the smallest possible split must improve speed.

## Measured result on the Pi (evaluation 100)

| Metric | Full ONNX CPU | Hailo patch front + CPU back |
|---|---:|---:|
| AP@[.50:.95] | 54.5152% | 54.6581% |
| AP50 | 72.5070% | 72.4476% |
| AP75 | 59.0498% | 58.3351% |
| Mean model execution | 387.33 ms | 397.85 ms |
| Mean model + box decoding | 396.74 ms | 407.36 ms |
| Median model + box decoding | 396.37 ms | 405.41 ms |
| p95 model + box decoding | 402.23 ms | 411.38 ms |

This first sweep was **2.68% slower**. A later balanced repeated measurement
(CPU 404.02 ms, hybrid 402.99 ms; paired difference 95% CI -3.13 to +1.03 ms)
does not establish a reliable speed difference. The patch projection alone has
not demonstrated an end-to-end speedup. See `partition-search.md`. The small +0.143 percentage-point AP
change on 100 images is not evidence that quantization generally improves accuracy;
AP50 and AP75 move in the other direction. Expand validation before a quality claim.

The HEF hash in the hardware report matches the final 128-image build. HailoRT 4.23
successfully executes this particular DFC 3.34 artifact; no driver upgrade was needed.
Pi before/after temperatures were 43.9 C/60.4 C; a progress spot-check reached 67.5 C,
with throttle flags 0x0. This is not a continuous peak-temperature/power measurement.

For image 5529, the first dequantized feature tensor has RMSE 0.00901, relative L2
error 4.26%, max absolute error 0.03731, SQNR 27.42 dB versus the float ONNX front.
That is a one-image quantization diagnostic. End-to-end task accuracy above uses
all 100 images. CPU output values on ARM differ slightly from the earlier Windows
runtime; task AP is close, but raw equality across devices is not asserted.

Frozen evidence: `experiments/rfdetr-dfc/` for parser/build failures and success;
`experiments/rfdetr-hybrid-pi/` for both prediction sets, timing rows, boundary
comparison, all 100 annotated images and contact sheet. SDK/HAR/HEF/ONNX/NPY binaries
remain local. All 17 project tests pass, including the portable decoder checks.
