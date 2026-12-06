# Second encoder MLP offload, 6 December 2026

The second encoder MLP (zero-based layer1) now compiles and executes on Hailo-8 between CPU pre/back parts. This run offloads only layer1; layer0 stays on CPU. The two individually validated HEFs are not yet a jointly validated two-block deployment.

## Correctness and compilation

The source is the QKV-disabled simplified graph, SHA256 91efc529e146f26b6ece35d193bbca8ed9e1c4ea37e9a25d07be30d0f68e644f6. Twelve tokenwise nodes: norm2, fc1, GELU, fc2, layer scale and residual. Input/output [1,4,145,384] NHWC. Full versus three-part CPU execution matches exactly on all100 evaluation images, maximum absolute error0.0. Calibration uses128 disjoint train images through this layer's actual frozen CPU pre-part, not evaluation images or layer0 features.

DFC3.34 parses and compiles successfully. HEF1360666bytes, SHA256 46515128abc687c544a49cc7f13467e4176b03842f842322e3dce9ad8d9d8d7a. Executed on the actual Pi/HailoRT4.23.0. Model hashes and train IDs are in the saved metadata.

## Real hardware results

| 100 fixed validation images | Original CPU | Layer1 hybrid |
|---|---:|---:|
| AP@[.50:.95] | 54.5152% | 55.0812% |
| AP50 | 72.5070% | 73.1587% |
| Mean model + decoding | 400.08 ms | 391.75 ms |
| p95 model + decoding | 403.32 ms | 410.99 ms |

The first sweep's mean improves while p95 worsens. Its noisy tail must not be hidden. The higher subset AP is not evidence that quantization generally improves accuracy. The frozen100 images are a development set, not unseen final validation.

Four-way balanced follow-up:20images x4repeats,80trials per mode, two excluded warmups per mode, cyclic order so each mode occupies each position once per image. All ORT sessions have four threads and spinning disabled. Times below are model-only, excluding decoding, image IO and preprocessing.

| Configuration | Mean model time |
|---|---:|
| Original CPU | 391.17 ms |
| QKV-disabled full CPU | 390.84 ms |
| Same pre/middle/back entirely CPU | 391.52 ms |
| Same pre/back with Hailo middle | 379.07 ms |

Hybrid minus original: -12.10ms, image-cluster bootstrap95%CI[-12.81,-11.09]ms, about3.09% less time. Hybrid minus identical CPU split: -12.46ms, CI[-12.85,-12.15]ms. CPU split matches the full rewritten graph within the recorded tolerances on every checked trial. All320 raw timing rows are saved. The second MLP therefore has a small isolated offload benefit on this workload, similar in scale to the first block. The two blocks were tested in separate runs, so these results do not establish which is faster.

Temperature57.6 to67.0C, throttle flags0x0. No continuous thermal peak or power measurement. Exploratory confidence intervals apply to this fixed small subset. Model loading is excluded; five ORT sessions remain resident during the four-way control.

## Reproduction

Use the laptop ONNX environment for preparation, the isolated Linux DFC environment for parsing/building and the Pi `.venv-hailo/bin/python` for hardware commands. Preserve all earlier artifacts by using these separate paths.

```text
scripts/prepare_rfdetr_mlp.py --layer 1 --source models/rfdetr-noqkvfusion/simplified.onnx --model-dir models/rfdetr-mlp1 --output-dir artifacts/rfdetr-mlp1
scripts/hailo_parse.py --model models/rfdetr-mlp1/middle.onnx --network-name rfdetr_mlp1 --input-name tokens --input-layout NHWC --output-dir artifacts/dfc-parse-mlp1
scripts/build_hailo_front.py --har artifacts/dfc-parse-mlp1/rfdetr_mlp1.har --output-dir artifacts/dfc-build-mlp1 --calibration artifacts/rfdetr-mlp1/calibration/tokens128.npy --input-shape 4,145,384 --hef-name rfdetr-mlp1.hef
```

Copy HEF to Pi `models/rfdetr-mlp1.hef` and CPU pre/back plus middle ONNX preserving their model paths. Then:

```text
scripts/run_rfdetr_hybrid.py --pre models/rfdetr-mlp1/pre-cut/front.onnx --back models/rfdetr-mlp1/post-cut/back.onnx --hef models/rfdetr-mlp1.hef --alternate-order --disable-spinning --limit 100 --output-dir artifacts/rfdetr-mlp1-pi
scripts/profile_hailo_contribution.py --layer 1
```

Evidence: `experiments/rfdetr-mlp1/` contains float validation, calibration metadata, parser/build reports, both100-image prediction JSONs, per-image timings, contact sheet and balanced profile. Binaries and full tensor arrays remain local.

Next experiment: connect both MLP offloads with the intervening CPU attention segment, verify float recomposition and actual Hailo context scheduling, then re-evaluate accuracy and speed. Savings from two standalone runs must not simply be added.
