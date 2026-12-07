# RF-DETR operator evidence matrix

DFC3.34.0 / Hailo-8 / HailoRT4.23.0. Original ONNX:1422 nodes. Status is scoped to the tested instance and graph variant. A CPU-resident operator is not automatically unsupported.

| Operator | Original nodes | Evidence status | Context |
|---|---:|---|---|
| Add | 154 | COMPILED_AND_EXECUTED_IN_MLP_SUBGRAPH | Selected instances in layer0/layer1 MLP; compiler may lower/fuse them. Does not prove every shape or dynamic form is supported. |
| And | 1 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Cast | 34 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Concat | 23 | LAYOUT_DEPENDENT_PARSER_FAILURE_AND_REWRITE | Initial CLS Tile lowered to batch Concat fails (UnsupportedConcatLayerError). Exact constant/window rewrites let the norm1 prefix parse; that prefix is not compiled. |
| Constant | 425 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| ConstantOfShape | 7 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Conv | 9 | COMPILED_AND_EXECUTED_IN_PATCH_SUBGRAPH | Patch projection Conv is lowered to SpaceToDepth plus1x1 Conv. This does not validate all nine full-model Conv nodes. |
| Cos | 4 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Div | 33 | COMPILED_AND_EXECUTED_IN_MLP_SUBGRAPH | Selected instances in layer0/layer1 MLP; compiler may lower/fuse them. Does not prove every shape or dynamic form is supported. |
| Equal | 6 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Erf | 12 | COMPILED_AND_EXECUTED_IN_MLP_SUBGRAPH | Selected instances in layer0/layer1 MLP; compiler may lower/fuse them. Does not prove every shape or dynamic form is supported. |
| Exp | 3 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Expand | 9 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Gather | 4 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| GatherElements | 2 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Gemm | 2 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Greater | 2 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| GridSample | 2 | NOT_ISOLATED | Deformable-attention sampling stays on CPU; earlier parser failures prevented a direct isolated verdict in these experiments. |
| LayerNormalization | 46 | COMPILED_AND_EXECUTED_IN_MLP_SUBGRAPH | Selected instances in layer0/layer1 MLP; compiler may lower/fuse them. Does not prove every shape or dynamic form is supported. |
| Less | 1 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| MatMul | 129 | COMPILED_AND_EXECUTED_IN_MLP_SUBGRAPH | Selected instances in layer0/layer1 MLP; compiler may lower/fuse them. Does not prove every shape or dynamic form is supported. Only fixed-weight fc1/fc2 instances are validated; activation-by-activation attention MatMul is not isolated. |
| Mul | 108 | COMPILED_AND_EXECUTED_IN_MLP_SUBGRAPH | Selected instances in layer0/layer1 MLP; compiler may lower/fuse them. Does not prove every shape or dynamic form is supported. |
| Not | 3 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| ReduceMax | 1 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| ReduceSum | 3 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Relu | 7 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Reshape | 107 | PARSER_AND_ALLOCATOR_LAYOUT_FAILURES | QKV prefix cannot classify attention Reshape; embeddings parse and quantize but allocator cannot add a needed Conv reshape. No claim that all Reshape nodes are unsupported. |
| Shape | 23 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Sigmoid | 8 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Sin | 4 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Slice | 58 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Softmax | 16 | SPECIFIC_ATTENTION_PARSER_FAILURE | Rewritten first/third-block prefixes report UnsupportedSoftmaxLayerError in encoder attention. This is a graph/layout-specific result, not a universal Softmax ban. |
| Split | 1 | VARIANT_SPECIFIC_PARSER_FAILURE | The onnxsim QKV-fused variant fails on feature Split axis-1. The original model has one Split, which was not separately tested; do not generalize this failure to every Split. |
| Sqrt | 42 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Sub | 2 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Tile | 2 | LAYOUT_DEPENDENT_PARSER_FAILURE_AND_REWRITE | Initial CLS Tile lowered to batch Concat fails (UnsupportedConcatLayerError). Exact constant/window rewrites let the norm1 prefix parse; that prefix is not compiled. |
| TopK | 1 | NOT_ISOLATED | CPU path; ranking discontinuity diagnosed across float runtimes. No isolated DFC compilation verdict for TopK. |
| Transpose | 101 | FULL_GRAPH_INTERNAL_PARSER_EXCEPTION | Full graph raises IndexError in transpose output-format handling. This is not a clean unsupported-operator diagnosis. |
| Unsqueeze | 19 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |
| Where | 8 | NOT_ISOLATED | Remains on CPU in this partition; no isolated NPU support verdict. |

## Evidence

- `full_parse`: [experiments/rfdetr-dfc/parse-full.json](../experiments/rfdetr-dfc/parse-full.json).
- `full_trace`: [experiments/rfdetr-dfc/parse-full-traceback.txt](../experiments/rfdetr-dfc/parse-full-traceback.txt).
- `initial_prefix`: [experiments/rfdetr-partition-search/rfdetr-cut-scan/parse.json](../experiments/rfdetr-partition-search/rfdetr-cut-scan/parse.json).
- `rewritten_prefix`: [experiments/rfdetr-partition-search/rfdetr-window-unrolled/parse.json](../experiments/rfdetr-partition-search/rfdetr-window-unrolled/parse.json).
- `embedding_build`: [experiments/rfdetr-partition-search/dfc-build-embeddings/report.json](../experiments/rfdetr-partition-search/dfc-build-embeddings/report.json).
- `patch_build`: [experiments/rfdetr-dfc/build-front.json](../experiments/rfdetr-dfc/build-front.json).
- `patch_hardware`: [experiments/rfdetr-hybrid-pi/summary.json](../experiments/rfdetr-hybrid-pi/summary.json).
- `mlp0_build`: [experiments/rfdetr-partition-search/dfc-build-mlp0/report.json](../experiments/rfdetr-partition-search/dfc-build-mlp0/report.json).
- `mlp1_build`: [experiments/rfdetr-mlp1/build.json](../experiments/rfdetr-mlp1/build.json).
- `joint_hardware`: [experiments/final-evaluation/summary.json](../experiments/final-evaluation/summary.json).
- `configuration`: [experiments/final-evaluation/frozen-config.json](../experiments/final-evaluation/frozen-config.json).

## Why this partition

The full parser fails internally before giving a complete support assessment. Prefix rewrites remove a proven CLS-layout blocker, but larger attention prefixes still fail on Split/Softmax; an embeddings-only build fails in allocation. In contrast, the two tokenwise MLP residual subgraphs compile and execute with verified HEF hashes. Their pre/attention bridge/back remain on CPU; float recomposition is exact and joint task accuracy is measured on200 held-out images. These are engineering reasons for the chosen cut, not proof that no better partition can exist.

LayerNorm and GELU are included in compiled MLP subgraphs after SDK lowering. GridSample and TopK have no isolated DFC verdict here. A complete prediction-versus-reality audit would require additional minimal isolated operator probes; this matrix reports only the existing evidence.
