"""Four-way paired control of CPU graph changes and first-MLP Hailo offload.

Run on the Pi. All ORT sessions use four threads with spinning disabled.
Times cover frozen input tensor to raw outputs, with no decoding or image IO.
"""
import json
import argparse
import subprocess
import time
import numpy as np
import onnxruntime as ort
import hailo_platform as hp
from run_rfdetr_hybrid import ROOT, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer',type=int,choices=[0,1],default=0)
    args=parser.parse_args()
    paths = {
        'original': 'models/rfdetr-nano-onnx/rfdetr-nano.onnx',
        'rewritten': 'models/rfdetr-noqkvfusion/simplified.onnx',
        'pre': 'models/rfdetr-noqkvfusion/pre-cut/front.onnx',
        'middle': 'models/rfdetr-mlp0/middle.onnx',
        'back': 'models/rfdetr-noqkvfusion/post-cut/back.onnx',
    }
    if args.layer:
        paths.update(pre=f'models/rfdetr-mlp{args.layer}/pre-cut/front.onnx',
                     middle=f'models/rfdetr-mlp{args.layer}/middle.onnx',
                     back=f'models/rfdetr-mlp{args.layer}/post-cut/back.onnx')
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1
    for key in ['session.intra_op.allow_spinning', 'session.inter_op.allow_spinning']:
        opt.add_session_config_entry(key, '0')
    sessions = {k: ort.InferenceSession(str(ROOT/p), opt,
                providers=['CPUExecutionProvider']) for k,p in paths.items()}
    source = ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy'
    metadata = json.loads((source.parent/'metadata.json').read_text())
    assert sha(source) == metadata['sha256']
    inputs = np.load(source, mmap_mode='r')
    hef_path = ROOT/f'models/rfdetr-mlp{args.layer}.hef'
    hef = hp.HEF(str(hef_path))
    iv, ov = hef.get_input_vstream_infos()[0], hef.get_output_vstream_infos()[0]
    if tuple(iv.shape) != (4,145,384):
        raise ValueError('Unexpected HEF layout')
    telemetry = lambda: {k: subprocess.check_output(['vcgencmd',k],text=True).strip()
                         for k in ['measure_temp','get_throttled']}
    before = telemetry()
    modes = ['original','rewritten','cpu_split','hybrid']
    rows, checks = [], []
    with hp.VDevice() as device:
        group = device.configure(hef,hp.ConfigureParams.create_from_hef(
            hef,interface=hp.HailoStreamInterface.PCIe))[0]
        ip = hp.InputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
        op = hp.OutputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
        for param in op.values(): param.user_buffer_format.order = hp.FormatOrder.NHWC
        with hp.InferVStreams(group,ip,op) as pipe, group.activate(group.create_params()):
            def run(mode,x):
                if mode in ['original','rewritten']:
                    return sessions[mode].run(None,{'input':x})
                tokens = sessions['pre'].run(None,{'input':x})[0]
                tokens = np.ascontiguousarray(tokens.reshape(1,4,145,384))
                if mode == 'cpu_split':
                    transformed = sessions['middle'].run(None,{'tokens':tokens})[0]
                else:
                    transformed = pipe.infer({iv.name:tokens})[ov.name]
                bridge = np.ascontiguousarray(transformed.reshape(4,145,384))
                return sessions['back'].run(None,{sessions['back'].get_inputs()[0].name:bridge})

            for mode in modes:
                for _ in range(2): run(mode,inputs[:1].copy())
            for repeat in range(4):
                for i in range(20):
                    x = inputs[i:i+1].copy()
                    offset = (repeat+i)%4
                    outputs = {}
                    for position,mode in enumerate(modes[offset:]+modes[:offset]):
                        start = time.perf_counter()
                        outputs[mode] = run(mode,x)
                        elapsed = (time.perf_counter()-start)*1000
                        rows.append(dict(repeat=repeat,index=i,position=position,mode=mode,model_ms=elapsed))
                    checks.append(all(np.allclose(a,b,rtol=1e-3,atol=1e-4)
                        for a,b in zip(outputs['rewritten'],outputs['cpu_split'])))
                print('Repeat',repeat+1,flush=True)
    means = {m:float(np.mean([r['model_ms'] for r in rows if r['mode']==m])) for m in modes}
    differences = {}
    for baseline in modes[:-1]:
        delta = np.array([np.mean([r['model_ms'] for r in rows if r['index']==i and r['mode']=='hybrid'])
                        -np.mean([r['model_ms'] for r in rows if r['index']==i and r['mode']==baseline])
                        for i in range(20)])
        rng = np.random.default_rng(42)
        boot = rng.choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
        differences[baseline] = dict(hybrid_minus_baseline_ms=float(delta.mean()),
            image_cluster_bootstrap_95ci_ms=list(map(float,np.percentile(boot,[2.5,97.5]))))
    report = dict(layer=args.layer,mean_model_ms=means,hybrid_comparisons=differences,
        image_count=20,repeats=4,trials_per_mode=80,
        cpu_split_matches_rewritten=all(checks),raw_rows=rows,
        hashes={**{k:sha(ROOT/p) for k,p in paths.items()},'hef':sha(hef_path)},
        input_sha256=sha(source),telemetry_before=before,telemetry_after=telemetry(),
        order='Four cyclic orders; each mode occupies each position once per image.',
        scope='Model only; excludes decoding, preprocessing, IO and loading.',
        limitations='Fixed development subset; same HEF as previous run. CPU split and hybrid share pre/back. No power measurement; five resident ORT sessions, all no-spin.')
    suffix=f'-mlp{args.layer}' if args.layer else ''
    out = ROOT/f'artifacts/rfdetr-hailo-contribution{suffix}.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='raw_rows'},indent=2))
    if not all(checks): raise SystemExit('CPU split validation failed')


if __name__ == '__main__':
    main()
