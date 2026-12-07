"""Count dense MAC-equivalent FLOPs in the frozen ONNX and the two offloaded MLPs.

Conv/MatMul/Gemm only, 1 MAC = 2 operations; no assumed transcendental cost.
Runtime Shape outputs resolve symbolic dimensions without copying activations.
"""
from collections import Counter
import csv
import json
import math
import numpy as np
import onnx
from onnx import helper,TensorProto
import onnxruntime as ort
from run_rfdetr_hybrid import ROOT,sha


def dense_macs(op,inputs,output,attributes=None):
    attributes=attributes or {}
    if op=='Conv':return math.prod(output)*math.prod(inputs[1][1:])
    if op=='MatMul':
        k=inputs[0][-1]
        if k!=(inputs[1][-2] if len(inputs[1])>1 else inputs[1][0]):raise ValueError('MatMul K mismatch')
        return math.prod(output)*k
    if op=='Gemm':return math.prod(output)*inputs[0][-2 if attributes.get('transA',0) else -1]
    raise ValueError(op)


def main():
    path=ROOT/'models/rfdetr-nano-onnx/rfdetr-nano.onnx';model=onnx.load(path)
    nodes=[n for n in model.graph.node if n.op_type in {'Conv','MatMul','Gemm'}]
    producers={name:i for i,n in enumerate(model.graph.node) for name in n.output}
    reached=set();pending=[o.name for o in model.graph.output]
    while pending:
        value=pending.pop()
        if value not in producers or producers[value] in reached:continue
        index=producers[value];reached.add(index);pending.extend(model.graph.node[index].input)
    if any(n.op_type in {'Conv','MatMul','Gemm'} and i not in reached for i,n in enumerate(model.graph.node)):
        raise ValueError('Unreachable dense nodes must not be counted')
    tensors=sorted({x for n in nodes for x in list(n.input[:2])+[n.output[0]]})
    shapes={v.name:list(v.dims) for v in model.graph.initializer}
    query=[name for name in tensors if name not in shapes]
    original_outputs=len(model.graph.output)
    for i,name in enumerate(query):
        output=f'__flops_shape_{i}'
        model.graph.node.append(helper.make_node('Shape',[name],[output],name=output))
        model.graph.output.append(helper.make_tensor_value_info(output,TensorProto.INT64,[None]))
    opt=ort.SessionOptions();opt.intra_op_num_threads=4
    session=ort.InferenceSession(model.SerializeToString(),opt,providers=['CPUExecutionProvider'])
    data=np.load(ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy',mmap_mode='r')
    observations=[]
    for index in range(2):
        values=session.run(None,{'input':data[index:index+1].copy()})[original_outputs:]
        observations.append({name:list(map(int,value)) for name,value in zip(query,values)})
    if observations[0]!=observations[1]:raise ValueError('Runtime shapes vary across probes')
    shapes.update(observations[0])
    selected=set();middle_hashes={}
    for layer in [0,1]:
        file=ROOT/f'models/rfdetr-mlp{layer}/middle.onnx'
        middle=onnx.load(file)
        selected.update(n.name for n in middle.graph.node if n.op_type in {'Conv','MatMul','Gemm'})
        middle_hashes[str(layer)]=sha(file)
    if not selected.issubset({n.name for n in nodes}):raise ValueError('Offload node names do not map to full model')
    rows=[]
    for n in nodes:
        attributes={a.name:helper.get_attribute_value(a) for a in n.attribute}
        inputs=[shapes[x] for x in n.input[:2]];output=shapes[n.output[0]]
        macs=dense_macs(n.op_type,inputs,output,attributes)
        if macs<=0:raise ValueError('Invalid dense operation count')
        rows.append(dict(name=n.name,op=n.op_type,input_shapes=inputs,output_shape=output,
                         macs=macs,flops_2_per_mac=2*macs,offloaded=n.name in selected))
    total=sum(r['macs'] for r in rows);offloaded=sum(r['macs'] for r in rows if r['offloaded'])
    counts=Counter(n.op_type for n in model.graph.node if not n.name.startswith('__flops_shape_'))
    report=dict(convention='Dense algorithmic operation proxy: Conv/MatMul/Gemm, 1MAC=2 FLOPs, batch1,384x384',
        source_sha256=sha(path),middle_sha256=middle_hashes,reachable_original_nodes=len(reached),
        dense_nodes=len(rows),offloaded_dense_nodes=len(selected),
        total_dense_macs=total,total_dense_gflops=2*total/1e9,offloaded_dense_macs=offloaded,
        offloaded_dense_gflops=2*offloaded/1e9,offloaded_dense_percent=100*offloaded/total,
        per_operator={op:dict(nodes=sum(r['op']==op for r in rows),macs=sum(r['macs'] for r in rows if r['op']==op)) for op in ['Conv','MatMul','Gemm']},
        omitted_operator_counts={op:count for op,count in counts.items() if op not in {'Conv','MatMul','Gemm'}},
        shape_probe_images=2,shape_probe_identical=True,rows=rows,
        limitations='Excludes bias additions, LayerNorm, GELU/Erf, Softmax, elementwise arithmetic, GridSample, indexing and memory traffic. Not an exhaustive all-operator FLOP total, actual hardware instructions, TOPS utilization, latency share or energy share. Hailo executes quantized operations, not literal floating-point arithmetic.')
    out=ROOT/'experiments/rfdetr-flops';out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'dense-operators.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in report.items() if k not in ['rows','omitted_operator_counts']},indent=2))


if __name__=='__main__':main()
