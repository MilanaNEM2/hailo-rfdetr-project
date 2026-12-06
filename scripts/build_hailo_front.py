"""Optimize and compile the parsed RF-DETR patch front with DFC 3.x.

Run only in the isolated Linux DFC environment. Saves stage evidence on failure.
Calibration input is already normalized and uses train2017, never evaluation100.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--har', default='artifacts/dfc-parse-front/rfdetr_patch_front.har')
    p.add_argument('--output-dir', default='artifacts/dfc-build-front')
    p.add_argument('--calibration',default='artifacts/rfdetr-calibration/calibration128-nhwc.npy')
    p.add_argument('--input-shape',default='384,384,3',help='Parsed HWC shape, excluding batch')
    p.add_argument('--hef-name',default='rfdetr-patch-front.hef')
    args = p.parse_args()
    out = ROOT/args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'stage': 'load',
        'status': 'RUNNING', 'target': 'hailo8', 'host': platform.platform(),
        'limitations': 'Compiled front only. Hardware load and full detector accuracy still require separate validation.'}
    started = time.perf_counter()
    try:
        if platform.system() != 'Linux' or platform.machine() != 'x86_64':
            raise RuntimeError('Requires the supported Linux x86_64 DFC environment')
        import numpy as np
        from hailo_sdk_client import ClientRunner
        report['dfc_version'] = importlib.metadata.version('hailo-dataflow-compiler')
        if report['dfc_version'].split('.')[0] != '3':
            raise RuntimeError('Requires DFC3.x for Hailo8')
        calibration_path = ROOT/args.calibration
        metadata = json.loads((calibration_path.parent/'metadata.json').read_text())
        if metadata['split'] != 'train2017' or not metadata['evaluation_disjoint']:
            raise ValueError('Calibration provenance invalid')
        if sha(calibration_path) != metadata['sha256']:
            raise ValueError('Calibration array checksum mismatch')
        data = np.load(calibration_path, mmap_mode='r')
        input_shape=tuple(map(int,args.input_shape.split(',')))
        if len(input_shape)!=3 or data.shape != (128,*input_shape) or data.dtype != np.float32 or not np.isfinite(data).all():
            raise ValueError('Expected finite float32 calibration128 matching explicit parsed input shape')
        har = ROOT/args.har
        report['parsed_har_sha256'] = sha(har)
        report['calibration_sha256'] = metadata['sha256']
        runner = ClientRunner(har=str(har), hw_arch='hailo8')
        hn = runner.get_hn_dict()
        (out/'parsed-network.json').write_text(json.dumps(hn,indent=2))
        inputs = [v for v in hn['layers'].values() if v['type'] == 'input_layer']
        shapes = [v.get('output_shapes') for v in inputs]
        report['parsed_input_shapes'] = shapes
        if len(inputs) != 1 or inputs[0]['output_shapes'][0] != [-1,*input_shape]:
            raise ValueError(f'Confirm parsed NHWC input contract before optimization: {shapes}')
        script = ('model_optimization_flavor(optimization_level=0, compression_level=0)\n'
                  'model_optimization_config(calibration, calibset_size=128, batch_size=1)\n')
        (out/'model.alls').write_text(script)
        runner.load_model_script(script)
        report['optimization_policy'] = 'CPU level0, compression0; vendor defaults otherwise; no extra normalization'
        report['calibration_samples_requested'] = 128
        report['stage'] = 'optimize'
        print('Optimizing the real front with 128 calibration images...',flush=True)
        (out/'optimization').mkdir(parents=True, exist_ok=True)
        runner.optimize(data,work_dir=str(out/'optimization'))
        quantized = out/'front-quantized.har'
        runner.save_har(str(quantized))
        report['quantized_har_sha256'] = sha(quantized)
        report['stage'] = 'compile'
        print('Compiling the quantized front for HAILO8...',flush=True)
        hef = runner.compile()
        path = out/args.hef_name
        path.write_bytes(hef)
        report.update(status='COMPILED_NOT_HARDWARE_VALIDATED',stage='compile_complete',
                      hef_sha256=sha(path),hef_bytes=len(hef))
    except Exception as error:
        report.update(status='ERROR',error_type=type(error).__name__,error=str(error))
        (out/'traceback.txt').write_text(traceback.format_exc())
        traceback.print_exc()
    report['elapsed_seconds'] = time.perf_counter()-started
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if report['status'] != 'COMPILED_NOT_HARDWARE_VALIDATED':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
