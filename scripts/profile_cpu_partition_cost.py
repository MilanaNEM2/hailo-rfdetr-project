"""Paired CPU-only control: original, simplified and recomposed MLP graph.

No Hailo calls; isolates CPU graph/partition overhead. Model-only timing.
"""
import json
import argparse
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort
from run_rfdetr_hybrid import ROOT, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--disable-spinning', action='store_true')
    args = parser.parse_args()
    paths = {
        'original': 'models/rfdetr-nano-onnx/rfdetr-nano.onnx',
        'simplified': 'models/rfdetr-candidates/simplified.onnx',
        'pre': 'models/rfdetr-mlp0/pre-cut/front.onnx',
        'middle': 'models/rfdetr-mlp0/middle.onnx',
        'back': 'models/rfdetr-mlp0/post-cut/back.onnx',
    }
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    if args.disable_spinning:
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        options.add_session_config_entry('session.inter_op.allow_spinning', '0')
    sessions = {k: ort.InferenceSession(str(ROOT / p), options,
                providers=['CPUExecutionProvider']) for k, p in paths.items()}
    source = ROOT / 'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy'
    meta = json.loads((source.parent / 'metadata.json').read_text())
    assert sha(source) == meta['sha256']
    inputs = np.load(source, mmap_mode='r')

    def run(mode, x):
        if mode != 'split':
            return sessions[mode].run(None, {'input': x})
        tokens = sessions['pre'].run(None, {'input': x})[0]
        y = sessions['middle'].run(None, {'tokens': tokens.reshape(1,4,145,384)})[0]
        return sessions['back'].run(None, {
            sessions['back'].get_inputs()[0].name: y.reshape(4,145,384)})

    modes = ['original', 'simplified', 'split']
    for mode in modes:
        for _ in range(2): run(mode, inputs[:1].copy())
    rows = []
    checks = []
    for repeat in range(3):
        for i in range(20):
            x = inputs[i:i+1].copy()
            offset = (repeat + i) % 3
            outputs = {}
            for position, mode in enumerate(modes[offset:] + modes[:offset]):
                start = time.perf_counter()
                outputs[mode] = run(mode, x)
                rows.append(dict(repeat=repeat,index=i,position=position,mode=mode,
                                 model_ms=(time.perf_counter()-start)*1000))
            checks.append(all(np.allclose(a,b,rtol=1e-3,atol=1e-4)
                              for a,b in zip(outputs['simplified'],outputs['split'])))
        print('Repeat', repeat+1, flush=True)
    summary = {m: float(np.mean([r['model_ms'] for r in rows if r['mode']==m])) for m in modes}
    report = dict(mean_model_ms=summary, image_count=20,repeats=3,
                  disable_spinning=args.disable_spinning,
                  split_matches_simplified=all(checks),raw_rows=rows,
                  hashes={k:sha(ROOT/p) for k,p in paths.items()},
                  scope='Frozen tensor to raw outputs; excludes decoding, preprocessing and IO.',
                  limitations='Development timing only. Cyclic order balanced over repeats. No NPU calls or power measurement.')
    suffix = '-no-spin' if args.disable_spinning else ''
    out = ROOT/f'artifacts/rfdetr-cpu-partition-cost{suffix}.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='raw_rows'},indent=2))


if __name__ == '__main__':
    main()
