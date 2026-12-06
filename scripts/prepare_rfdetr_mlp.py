"""Extract a middle MLP residual block for CPU -> Hailo -> CPU execution.

The middle accepts [1,4,145,384], an added size-one outer axis over the exact
[4,145,384] token tensor. LayerNorm/linear/GELU/residual all act independently
on each token, so this axis does not mix tokens or alter the trained weights.
"""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
import onnx
from onnx import helper,TensorProto
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--source',default='models/rfdetr-candidates/simplified.onnx')
    parser.add_argument('--model-dir',default='models/rfdetr-mlp0')
    parser.add_argument('--output-dir',default='artifacts/rfdetr-mlp0')
    args=parser.parse_args()
    if not 0<=args.layer<12:parser.error('Encoder layer must be 0..11')
    sys.path.insert(0,str(ROOT/'src'))
    from hailo_project.graph import split_model
    source=ROOT/args.source;model=onnx.load(source)
    start=next(i for i,n in enumerate(model.graph.node) if n.name.endswith(f'/layer.{args.layer}/norm2/LayerNormalization'))
    end=next(i for i,n in enumerate(model.graph.node) if n.name.endswith(f'/layer.{args.layer}/Add_1'))
    before=model.graph.node[start].input[0];after=model.graph.node[end].output[0]
    directory=ROOT/args.model_dir;directory.mkdir(parents=True,exist_ok=True)
    split_model(source,[before],directory/'pre-cut');split_model(source,[after],directory/'post-cut')
    middle=[deepcopy(n) for n in model.graph.node[start:end+1]]
    allowed={'LayerNormalization','MatMul','Add','Div','Erf','Mul'}
    if any(n.op_type not in allowed for n in middle):raise ValueError('Middle no longer token-pointwise')
    produced={o for n in middle for o in n.output};constants={x.name:x for x in model.graph.initializer}
    external={i for n in middle for i in n.input if i not in produced and i not in constants}
    if external!={before}:raise ValueError(f'Incomplete MLP frontier: {external}')
    for n in middle:
        for i,name in enumerate(n.input):
            if name==before:n.input[i]='tokens'
    used={i for n in middle for i in n.input}
    graph=helper.make_graph(middle,f'rfdetr_mlp{args.layer}',[helper.make_tensor_value_info('tokens',TensorProto.FLOAT,[1,4,145,384])],
        [helper.make_tensor_value_info(after,TensorProto.FLOAT,[1,4,145,384])],
        initializer=[deepcopy(v) for k,v in constants.items() if k in used])
    m=helper.make_model(graph,opset_imports=list(model.opset_import));m.ir_version=model.ir_version
    onnx.checker.check_model(m);onnx.save(m,directory/'middle.onnx')
    opt=ort.SessionOptions();opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    opt.add_session_config_entry('session.inter_op.allow_spinning','0')
    paths={'full':source,'pre':directory/'pre-cut/front.onnx','middle':directory/'middle.onnx','back':directory/'post-cut/back.onnx'}
    sessions={k:ort.InferenceSession(str(v),opt,providers=['CPUExecutionProvider']) for k,v in paths.items()}
    inputs=np.load(ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy',mmap_mode='r');checks=[]
    for i in range(100):
        tensor=inputs[i:i+1].copy();expected=sessions['full'].run(None,{'input':tensor})
        tokens=sessions['pre'].run(None,{'input':tensor})[0]
        transformed=sessions['middle'].run(None,{'tokens':tokens.reshape(1,4,145,384)})[0]
        actual=sessions['back'].run(None,{after:transformed.reshape(4,145,384)})
        checks.append({'index':i,'allclose':all(np.allclose(x,y,rtol=1e-3,atol=1e-4) for x,y in zip(expected,actual)),
                       'max_abs_error':max(float(np.abs(x-y).max()) for x,y in zip(expected,actual))})
    out=ROOT/args.output_dir;out.mkdir(parents=True,exist_ok=True)
    report={'status':'PASS' if all(x['allclose'] for x in checks) else 'NUMERICAL_MISMATCH',
        'layer':args.layer,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'model_hashes':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},
        'middle_nodes':len(middle),'before':before,'after':after,'middle_shape':[1,4,145,384],
        'input_bytes':4*145*384*4,'output_bytes':4*145*384*4,'image_count':100,'checks':checks,
        'limitations':'CPU float three-part validation against simplified graph. No DFC/hardware result implied.'}
    (out/'float-validation.json').write_text(json.dumps(report,indent=2)+'\n')
    # Keep evaluation and calibration separate: transform train-only calibration
    # through the frozen CPU pre-part, not through any evaluation input.
    calib_source=ROOT/'artifacts/rfdetr-calibration/calibration128-nhwc.npy'
    metadata=json.loads((calib_source.parent/'metadata.json').read_text())
    assert metadata['split']=='train2017' and metadata['evaluation_disjoint']
    assert hashlib.sha256(calib_source.read_bytes()).hexdigest()==metadata['sha256']
    calib=np.load(calib_source,mmap_mode='r');cd=out/'calibration';cd.mkdir(exist_ok=True)
    cp=cd/'tokens128.npy';arr=np.lib.format.open_memmap(cp,mode='w+',dtype=np.float32,shape=(128,4,145,384))
    for i in range(128):
        tensor=np.ascontiguousarray(calib[i:i+1].transpose(0,3,1,2))
        arr[i]=sessions['pre'].run(None,{'input':tensor})[0]
    arr.flush()
    (cd/'metadata.json').write_text(json.dumps({'purpose':'calibration','split':'train2017',
        'evaluation_disjoint':True,'image_ids':metadata['image_ids'],'shape':list(arr.shape),
        'sha256':hashlib.sha256(cp.read_bytes()).hexdigest(),
        'pre_model_sha256':hashlib.sha256(paths['pre'].read_bytes()).hexdigest(),
        'source_calibration_sha256':metadata['sha256'],'min':float(arr.min()),'max':float(arr.max()),
        'limitations':'Real intermediate train-image features. Already normalized by the native pre-model; do not normalize again.'},indent=2)+'\n')
    print(report['status'],'max',max(x['max_abs_error'] for x in checks),flush=True)
    if report['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
