# Related work for the partitioning project

Sources inspected on 21 November 2026. These are methodological analogues, not evidence that RF-DETR already compiles on Hailo-8. We have not reproduced their experiments.

## 1. Split Computing for Complex Object Detectors (Matsubara and Levorato, 2020)

- [Paper](https://arxiv.org/abs/2007.13312) and [authors' code](https://github.com/yoshitomo-matsubara/hnd-ghnd-object-detectors).
- Studies splitting R-CNN detectors into device-side and server-side parts on COCO 2017. Its evaluation discusses Raspberry Pi 4, Jetson TX2 and an RTX 2080 Ti desktop. Read the experiment setup before attributing a particular split result to one hardware pair.
- Useful lesson: intermediate feature tensors can be expensive to send; a naive split can fail to improve total latency. Record boundary tensor sizes and the complete processing time, not just accelerator execution.
- Difference: CNN/R-CNN and network offloading rather than RF-DETR with a local Hailo NPU/CPU boundary. Its learned bottleneck methods can alter the model and require training; our first stage preserves the float graph.

**Best first paper to discuss with the supervisor:** same object-detection task, concrete split issue and available implementation.

## 2. SC2 Benchmark (Matsubara et al., TMLR 2023)

- [Official repository](https://github.com/yoshitomo-matsubara/sc2-benchmark) and [paper](https://arxiv.org/abs/2203.08875).
- A maintained research framework for supervised compression in split computing, including detection. Runs an early part locally and sends an intermediate representation to an edge server.
- Useful for evaluating local computation, transferred representation size and task accuracy together. Adapt its evaluation questions; do not import its full training stack before the baseline works.
- Difference: primarily compressed device/server communication. It does not solve the Hailo operator audit or provide a validated RF-DETR HEF.

## 3. OpenVINO HETERO (Intel reference implementation)

- [Official heterogeneous execution guide and code examples](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/hetero-execution.html).
- Assigns operations/subgraphs to devices such as GPU and CPU, with fallback for unsupported operations. Subgraphs exchange intermediate tensors.
- Closest software analogy to our supported-accelerator/CPU-remainder approach. Its documentation also explains why excessive crossings can make heterogeneous inference slower.
- Difference: OpenVINO's device plugins are not Hailo's Dataflow Compiler/HailoRT. Automatic fallback in OpenVINO must not be presented as a Hailo capability. This is a platform reference, not a separate RF-DETR deployment paper.

## 4. EASTER (Guo et al., IEEE TCAD 2024)

- [Authors' institution-hosted paper](https://liacs.leidenuniv.nl/~stefanovtp/pdf/TCAD_24.pdf), DOI: [10.1109/TCAD.2024.3438995](https://doi.org/10.1109/TCAD.2024.3438995).
- Demonstrates distributed transformer execution on up to eight NVIDIA Jetson Xavier NX devices over a gigabit network, including ViT-16, GPT2-Large and Vicuna-7B.
- Useful transformer-specific comparison: compute, communication/synchronization and memory are measured separately.
- Difference: multiple Jetson devices and fault robustness, not an operator-limited Hailo front-end. We verified the paper, but have not established an official runnable code repository for it.

## What our experiments should record

For each proposed boundary: exact ONNX tensor names, shapes, dtypes and bytes; full versus split float error; parse/optimise/compile/run stage; chosen model/checkpoint/tool versions; total latency and a stage breakdown. Hardware data remains pending. An operator name alone does not establish support; attributes, shapes, constant operands, graph context and toolchain version matter.
