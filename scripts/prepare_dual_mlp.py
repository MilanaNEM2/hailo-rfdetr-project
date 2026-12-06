"""Extract the CPU attention bridge between MLP0 and MLP1; validate all five parts."""
import json
import onnx
import numpy as np
import onnxruntime as ort
from run_rfdetr_hybrid import ROOT,sha


def main():
    source=ROOT/'models/rfdetr-noqkvfusion/simplified.onnx'
    model=onnx.load(source)
    start=next(n.output[0] for n in model.graph.node if n.name.endswith('/layer.0/Add_1'))
    end=next(n.input[0] for n in model.graph.node if n.name.endswith('/layer.1/norm2/LayerNormalization'))
    directory=ROOT/'models/rfdetr-dual-mlp';directory.mkdir(exist_ok=True)
    bridge=directory/'bridge.onnx'
    onnx.utils.extract_model(str(source),str(bridge),[start],[end])
    paths={'full':source,'pre':ROOT/'models/rfdetr-noqkvfusion/pre-cut/front.onnx',
           'middle0':ROOT/'models/rfdetr-mlp0/middle.onnx','bridge':bridge,
           'middle1':ROOT/'models/rfdetr-mlp1/middle.onnx','back':ROOT/'models/rfdetr-mlp1/post-cut/back.onnx'}
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    opt.add_session_config_entry('session.inter_op.allow_spinning','0')
    sessions={k:ort.InferenceSession(str(p),opt,providers=['CPUExecutionProvider']) for k,p in paths.items()}
    data=np.load(ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy',mmap_mode='r')
    checks=[]
    for i in range(100):
        x=data[i:i+1].copy();expected=sessions['full'].run(None,{'input':x})
        tokens=sessions['pre'].run(None,{'input':x})[0]
        for key in ['middle0','bridge','middle1']:
            s=sessions[key];feed=tokens.reshape(1,4,145,384) if key.startswith('middle') else tokens.reshape(4,145,384)
            tokens=s.run(None,{s.get_inputs()[0].name:feed})[0]
        s=sessions['back'];actual=s.run(None,{s.get_inputs()[0].name:tokens.reshape(4,145,384)})
        checks.append(dict(index=i,allclose=all(np.allclose(a,b,rtol=1e-3,atol=1e-4) for a,b in zip(expected,actual)),
                           max_abs_error=max(float(np.abs(a-b).max()) for a,b in zip(expected,actual))))
    out=ROOT/'artifacts/rfdetr-dual-mlp';out.mkdir(exist_ok=True)
    report=dict(status='PASS' if all(c['allclose'] for c in checks) else 'FAIL',
                image_count=100,checks=checks,hashes={k:sha(p) for k,p in paths.items()},
                bridge_input=start,bridge_output=end,bridge_nodes=len(onnx.load(bridge).graph.node),
                limitations='Float CPU recomposition only; no quantized or hardware result implied.')
    (out/'float-validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['status'],max(c['max_abs_error'] for c in checks),flush=True)
    if report['status']!='PASS':raise SystemExit(1)


if __name__=='__main__':main()
