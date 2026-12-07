"""Experimental dynamic INT8 for only the remaining CPU encoder MLP linear layers.

Attention, detector heads, CPU pre/bridge and Hailo HEFs remain unchanged.
Activations are quantized dynamically; this does not use evaluation calibration.
"""
from collections import Counter
import json
import onnx
import numpy as np
from onnxruntime.quantization import quantize_dynamic,QuantType
from run_rfdetr_hybrid import ROOT,sha


def main():
    source=ROOT/'models/rfdetr-mlp1/post-cut/back.onnx';model=onnx.load(source)
    names=[n.name for n in model.graph.node if n.op_type=='MatMul' and
           ('/mlp/fc1/' in n.name or '/mlp/fc2/' in n.name)]
    if len(names)!=20:raise ValueError(f'Expected two linear layers in each of ten remaining encoder MLPs: {len(names)}')
    out=ROOT/'models/rfdetr-cpu-int8';out.mkdir(exist_ok=True)
    target=out/'back.onnx'
    quantize_dynamic(source,target,op_types_to_quantize=['MatMul'],nodes_to_quantize=names,
        weight_type=QuantType.QInt8,per_channel=True,reduce_range=False,
        extra_options={'MatMulConstBOnly':True})
    quantized=onnx.load(target);onnx.checker.check_model(quantized)
    counts=Counter(n.op_type for n in quantized.graph.node)
    if counts['MatMulInteger']!=20:raise ValueError('Expected exactly20 quantized MatMul nodes')
    original_weights={i.name:i for i in model.graph.initializer}
    candidate_weights={i.name:i for i in quantized.graph.initializer}
    untouched={n.input[1] for n in model.graph.node if n.op_type=='MatMul'
               and n.name not in names and n.input[1] in original_weights}
    for name in untouched:
        if name not in candidate_weights:
            raise ValueError(f'Unexpected change to attention/head weight: {name}')
        a=onnx.numpy_helper.to_array(original_weights[name]);b=onnx.numpy_helper.to_array(candidate_weights[name])
        if a.dtype!=b.dtype or not np.array_equal(a,b):
            raise ValueError(f'Changed attention/head weight values: {name}')
    report=dict(status='PREPARED_NOT_HARDWARE_VALIDATED',source_sha256=sha(source),candidate_sha256=sha(target),
        original_bytes=source.stat().st_size,candidate_bytes=target.stat().st_size,selected_nodes=names,
        unchanged_other_matmul_weight_tensors=len(untouched),
        operator_counts=dict(counts),policy='Dynamic uint8 activations / per-output-channel signed int8 constant weights, only encoder MLP fc1/fc2 in CPU back.',
        limitations='Experimental CPU-side precision change, not an additional NPU offload. Development timing/accuracy required; frozen final200-image configuration remains unchanged.')
    directory=ROOT/'artifacts/rfdetr-cpu-int8';directory.mkdir(exist_ok=True)
    (directory/'preparation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
