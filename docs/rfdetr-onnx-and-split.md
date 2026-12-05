# RF-DETR ONNX diagnosis and first real split — 6 December 2026

## What changed in our understanding

The original raw-output mismatch remains reproducible; tolerances were not relaxed,
weights were not retrained, and the original ONNX was not modified. A targeted
diagnostic exposed its encoder TopK scores/indices and captured the same native
PyTorch selection. For COCO image **22705**, two ranking positions swap even though
the selected token set is unchanged. The largest score difference before selection
is 2.86e-5. The ordered decoder query initialization changes downstream outputs.

Replaying the ONNX indices in PyTorch reduces the maximum box error from 0.57836
to 6.24e-5 and the maximum logit error from 2.84867 to 1.13e-4. Both then pass the
original rtol=1e-3/atol=1e-4 checks. This is causal evidence for that image, not a
deployment workaround: **never freeze one image's TopK indices into the detector**.
All three diagnostic images pass with common indices. Other failing images have
not each been subjected to this causal replay.

## Task-level evaluation of unmodified models

Both models processed the fixed 100-image set, using identical inputs, the pinned
RF-DETR postprocessor (top300, confidence>0.001), explicit class-name-to-COCO-ID
mapping and official pycocotools. This reproduces the earlier native AP exactly.

| Metric | Native PyTorch | Original ONNX / CPU |
|---|---:|---:|
| AP@[.50:.95] | 0.545132138 | 0.545131688 |
| AP50 | 0.725070619 | 0.725069942 |
| AP75 | 0.590497342 | 0.590497618 |

AP difference is -4.50e-7 (about -0.000045 percentage points). Strict raw-output
allclose passes on 90/100 images. Task-level agreement on this development subset
does not establish raw equality, universal accuracy equivalence, or INT8 behavior.
Diagnostic forward timings have no warmup and are not a benchmark.

## First complete real-model frontier

The split is after DINOv2's first patch-projection convolution. The extractor
verifies that every dependency of the back graph is either a constant or supplied
through the boundary. It does not silently omit residual paths.

| Part | Contents / contract |
|---|---|
| Front | Cast + Conv, 2 nodes; normalized float input `[1,3,384,384]` |
| Boundary | float32 `[1,384,24,24]`, 884736 bytes = 864 KiB |
| Back | Remaining 1420 nodes, outputs `dets` and `labels` |

CPU ONNX Runtime full versus front→back comparison passed **200/200 output checks
on 100 images**, maximum absolute error **0.0**. The first convolution is a small,
conservative starting point. It is not an optimal split, and no speed benefit is
claimed. 1420 nodes remain on the back side. This check compares split ONNX to full
ONNX; it does not erase the separate native-PyTorch TopK differences.

Local model files: `models/rfdetr-patch-split/front.onnx`, `back.onnx`, `contract.json`.
The compiler still has to accept the actual convolution attributes/shape. An
operator named Conv alone is not evidence that Hailo supports this instance.

## Calibration preparation

Prepared `artifacts/rfdetr-calibration/calibration128-nhwc.npy`: float32
`[128,384,384,3]`, RGB, tensor bilinear resize with antialias=False, ImageNet mean/std.
Every source JPEG hash was verified, and calibration/train2017 IDs are disjoint
from evaluation/val2017. Metadata contains the complete ID list and file checksum.

This is **prepared input data**, not completed calibration. Confirm the parsed
DFC input layout before use. Values are already normalized; do not normalize them
again in a model script. Calibration arrays and ONNX weights remain ignored by Git.

## DFC is the next external dependency

HailoRT executes HEF files on the Pi. Hailo Dataflow Compiler (DFC) creates them on
a supported build host. The official Hailo compatibility notice assigns Hailo-8/8L
to **DFC 3.x + Model Zoo 2.x**; DFC 5.x targets a different device family.

The available WSL distro `IAS0360-Lab` is Ubuntu24.04 x86_64, Python3.12.3, with
about6.4GiB RAM visible and no DFC installed. Running `hailo_parse.py` there records
**BLOCKED_DFC_NOT_INSTALLED**, before invoking any parser. This is not a failed
RF-DETR parse and does not establish unsupported operations. Check the exact SDK
release's Ubuntu/Python/RAM requirements; this WSL resource allocation may be
insufficient. A supervised university build host may be preferable.

To unblock:

1. Sign in/register at [Hailo Developer Zone](https://hailo.ai/developer-zone/), or ask
   the supervisor for the university's existing DFC host/access.
2. Obtain the **Hailo-8 DFC 3.x Linux x86_64** installer/wheel or matching Software
   Suite. Check release compatibility with the deployed HailoRT4.23 stack before
   installation. Do not select the Hailo-10 compiler. An account login alone does
   not install the SDK; file access may require approval from Hailo.
3. Install according to that release's instructions in an isolated supported Linux
   environment. The Pi's `hailo-all` package is not the compiler.
4. Run `python scripts/hailo_parse.py` against the extracted front. The script's SDK
   branch is prepared but untested until a real DFC installation is available.
5. Inspect the parsed input/layout, then optimize with the separate calibration set,
   compile for hailo8, and compare the quantized front plus CPU back on evaluation100.

Do not move to INT8 accuracy or speedup claims before those steps produce real
evidence. The full model's LayerNormalization, attention MatMul, GridSample and
TopK still need SDK-specific review; inventory hints are not support verdicts.

## Reproduce the completed work

In the existing Windows `.venv-rfdetr` environment, from the project root:

```powershell
.\.venv-rfdetr\Scripts\python.exe scripts/diagnose_rfdetr_topk.py --limit 3
.\.venv-rfdetr\Scripts\python.exe scripts/evaluate_rfdetr_onnx.py --limit 100
.\.venv-rfdetr\Scripts\python.exe scripts/prepare_rfdetr_split.py --check-images 100
.\.venv-rfdetr\Scripts\python.exe scripts/prepare_hailo_calibration.py
```

Requires the original RF-DETR export and downloaded weights. On another machine,
first follow `rfdetr-baseline.md` to install/export (the strict raw mismatch status
is expected; it still writes the ONNX file). New runs go to ignored `artifacts/`.
The shared frozen reports/ONNX predictions/preview are in
`experiments/rfdetr-onnx-validation/`.

Sources: [RF-DETR export documentation](https://rfdetr.roboflow.com/latest/exports/advanced/),
[official Hailo compatibility notice](https://github.com/hailo-ai/hailo_model_zoo),
and the locally installed RF-DETR1.12.1 transformer/export source inspected for
the TopK diagnostic. Numeric conclusions above are our own measured results.

Follow-up: DFC has now been obtained and a real Hailo/CPU prototype tested. See [DFC and hardware results](dfc-and-hybrid.md); earlier compiler-access blockers describe the previous stage.
