"""Prepare complete RF-DETR prefix frontiers and probe the real Hailo parser.

Preparation uses the separately simplified static graph, not the original export.
Only parser-successful candidates may proceed to quantization/hardware testing.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
MODEL_ROOT=ROOT/'models/rfdetr-candidates'
REPORT_ROOT=ROOT/'artifacts/rfdetr-cut-scan'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    import numpy as np
    import onnx
    import onnxruntime as ort
    sys.path.insert(0,str(ROOT/'src'))
    from hailo_project.graph import split_model
    source=MODEL_ROOT/'simplified.onnx'
    model=onnx.load(source)
    wanted={'embeddings':'/embeddings/Add', 'norm1':'/layer.0/norm1/LayerNormalization',
            'qkv':'/layer.0/attention/attention/value/Add', 'block1':'/layer.0/Add_1',
            'block3':'/layer.2/Add_1'}
    points={key:next(i for i,n in enumerate(model.graph.node) if n.name.endswith(suffix))
            for key,suffix in wanted.items()}
    constants={v.name for v in model.graph.initializer}
    options=ort.SessionOptions();options.intra_op_num_threads=4
    full=ort.InferenceSession(str(source),options,providers=['CPUExecutionProvider'])
    original=ort.InferenceSession(str(ROOT/'models/rfdetr-nano-onnx/rfdetr-nano.onnx'),options,providers=['CPUExecutionProvider'])
    inputs=np.load(ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy',mmap_mode='r')
    report={'source_sha256':sha(source),'source_nodes':len(model.graph.node),
            'original_comparison':[], 'candidates':[],
            'limitations':'Three-image float checks only. Simplification can change floating-point ordering; full task evaluation required before deployment.'}
    for i in range(3):
        feeds={'input':inputs[i:i+1].copy()}
        a=original.run(None,feeds);b=full.run(None,feeds)
        report['original_comparison'].append({'index':i,'outputs':[{'allclose':bool(np.allclose(x,y,rtol=1e-3,atol=1e-4)),
            'max_abs_error':float(np.abs(x-y).max())} for x,y in zip(a,b)]})
    for name,cut in points.items():
        produced={o for n in model.graph.node[:cut+1] for o in n.output}
        needed={x for n in model.graph.node[cut+1:] for x in n.input}
        needed|={v.name for v in model.graph.output}
        boundary=sorted((produced&needed)-constants)
        directory=source.parent/name
        contract=split_model(source,boundary,directory)
        front=ort.InferenceSession(str(directory/'front.onnx'),options,providers=['CPUExecutionProvider'])
        back=ort.InferenceSession(str(directory/'back.onnx'),options,providers=['CPUExecutionProvider'])
        checks=[];frontier=[]
        for i in range(3):
            feeds={'input':inputs[i:i+1].copy()};a=full.run(None,feeds)
            features=front.run(None,feeds)
            bridge={v.name:x for v,x in zip(front.get_outputs(),features)}
            if not frontier:
                frontier=[{'name':k,'shape':list(v.shape),'bytes':v.nbytes} for k,v in bridge.items()]
            b=back.run(None,bridge)
            checks.extend({'index':i,'allclose':bool(np.allclose(x,y,rtol=1e-3,atol=1e-4)),
                           'max_abs_error':float(np.abs(x-y).max())} for x,y in zip(a,b))
        entry={'name':name,'cut_index':cut,'front_nodes':len(onnx.load(directory/'front.onnx').graph.node),
               'boundary':frontier,'boundary_bytes':sum(x['bytes'] for x in frontier),'contract':contract,
               'float_checks':checks,'float_status':'PASS' if all(x['allclose'] for x in checks) else 'NUMERICAL_MISMATCH',
               'front_sha256':sha(directory/'front.onnx')}
        report['candidates'].append(entry);print(name,entry['float_status'],entry['boundary_bytes'],flush=True)
        del front,back;gc.collect()
    out=REPORT_ROOT;out.mkdir(parents=True,exist_ok=True)
    (out/'preparation.json').write_text(json.dumps(report,indent=2)+'\n')


def parse():
    import importlib.metadata
    from hailo_sdk_client import ClientRunner
    out=REPORT_ROOT;out.mkdir(parents=True,exist_ok=True)
    prepared=json.loads((out/'preparation.json').read_text())
    report={'dfc_version':importlib.metadata.version('hailo-dataflow-compiler'),'target':'hailo8','candidates':[],
            'limitations':'Parsing is not compilation or evidence of hardware speed/accuracy.'}
    for entry in prepared['candidates']:
        name=entry['name'];directory=out/name;directory.mkdir(exist_ok=True)
        row={'name':name,'front_sha256':entry['front_sha256'],'status':'RUNNING'}
        start=time.perf_counter()
        try:
            runner=ClientRunner(hw_arch='hailo8')
            runner.translate_onnx_model(str(MODEL_ROOT/name/'front.onnx'),f'rfdetr_{name}')
            runner.save_har(str(directory/'front.har'))
            (directory/'parsed-network.json').write_text(json.dumps(runner.get_hn_dict(),indent=2))
            row['status']='PARSED_NOT_COMPILED'
            del runner
        except Exception as error:
            row.update(status='ERROR',error_type=type(error).__name__,error=str(error))
            (directory/'traceback.txt').write_text(traceback.format_exc())
        row['seconds']=time.perf_counter()-start;report['candidates'].append(row)
        (out/'parse.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(row),flush=True);gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','parse'])
    p.add_argument('--model-dir',default='models/rfdetr-candidates')
    p.add_argument('--report-dir',default='artifacts/rfdetr-cut-scan')
    args=p.parse_args();MODEL_ROOT=ROOT/args.model_dir;REPORT_ROOT=ROOT/args.report_dir
    prepare() if args.stage=='prepare' else parse()
