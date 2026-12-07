# RF-DETR dense operation accounting

Frozen ONNX, batch1,384x384; all1422 nodes are reachable from detector outputs. Count all140 Conv/MatMul/Gemm nodes, including activation-by-activation attention products. Symbolic dimensions are resolved by runtime Shape outputs on two development inputs; all observed shapes match. The ONNX source hash matches the deployed reference.

| Dense work | MACs | GFLOPs (2 operations/MAC) |
|---|---:|---:|
| Full exported detector | 15,876,784,128 | 31.753568 |
| Selected MLP0 + MLP1 | 1,368,391,680 | 2.736783 |

**Selected share: 8.6188% of dense MAC-equivalent work.** This is four selected linear MatMul nodes, not a node-count percentage and not a latency or utilization percentage. The remaining MLP operations are also on Hailo but are outside this dense metric.

Formula: Conv MACs = output elements x product(weight dimensions after output-channel axis). MatMul MACs = output elements x contraction dimension. Gemm uses the transposed-A convention when present. One MAC is counted as2 operations, the common multiply-plus-add proxy; bias costs are excluded consistently.

This is NOT an exhaustive all-operator FLOP total. It excludes scalar bias/elementwise operations, LayerNorm, Softmax, GELU/Erf, GridSample interpolation, shape/index operations and memory traffic. Costs of transcendental functions are not assigned arbitrary scalar-FLOP constants. Hailo executes quantized operations, so these algorithmic FLOPs are not literal hardware floating-point instructions or a fraction of26TOPS. State the denominator explicitly when using8.62% in the report.

Raw per-node input/output shapes and counts are in `experiments/rfdetr-flops/summary.json` and `dense-operators.csv`. Reproduce with `.venv/Scripts/python.exe scripts/count_rfdetr_flops.py` on the laptop, using the existing source/middle ONNX and frozen development inputs. Tests cover grouped convolution, batched MatMul, transposed Gemm and invalid contraction dimensions.
