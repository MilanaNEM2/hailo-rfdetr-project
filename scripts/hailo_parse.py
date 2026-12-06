"""Record real Hailo DFC parsing, or explicit preflight blockage (never fake support).

Run inside a supported Linux x86_64 virtual environment containing a licensed
Hailo Dataflow Compiler 3.x installation for Hailo-8. No optimization/compile here.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='models/rfdetr-patch-split/front.onnx')
    p.add_argument('--output-dir', default='artifacts/dfc-parse-front')
    p.add_argument('--network-name', default='rfdetr_patch_front')
    p.add_argument('--input-layout',choices=['NCHW','NHWC'],default='NCHW')
    p.add_argument('--input-name',default='input')
    args = p.parse_args()
    path = ROOT/args.model
    out = ROOT/args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'stage': 'preflight',
        'status': 'RUNNING', 'os': platform.system(), 'machine': platform.machine(),
        'python': platform.python_version(), 'target': 'hailo8', 'model': args.model,
        'limitations': 'Parsing does not prove optimization, compilation or hardware correctness.'}
    try:
        if not path.is_file():
            report.update(status='BLOCKED_MODEL_MISSING', error='Prepare the real split first')
        else:
            report['onnx_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            if platform.system() != 'Linux' or platform.machine() not in {'x86_64','AMD64'}:
                report.update(status='BLOCKED_HOST', error='Run in supported x86_64 Linux DFC environment')
            elif importlib.util.find_spec('hailo_sdk_client') is None:
                report.update(status='BLOCKED_DFC_NOT_INSTALLED', error='HailoRT is not the Dataflow Compiler. Obtain DFC 3.x for Hailo-8 from Hailo Developer Zone.')
            else:
                version = importlib.metadata.version('hailo-dataflow-compiler')
                report['dfc_version'] = version
                if version.split('.')[0] != '3':
                    report.update(status='BLOCKED_DFC_VERSION', error='Hailo-8 requires DFC 3.x; do not use Hailo-10 DFC 5.x')
                else:
                    from hailo_sdk_client import ClientRunner
                    report['stage'] = 'parse'
                    runner = ClientRunner(hw_arch='hailo8')
                    extra={}
                    if args.input_layout=='NHWC':
                        from hailo_sdk_client.exposed_definitions import Dims
                        extra['net_input_format']={args.input_name:[Dims.BATCH,Dims.HEIGHT,Dims.WIDTH,Dims.CHANNELS]}
                    report['input_layout']=args.input_layout
                    runner.translate_onnx_model(str(path), args.network_name,**extra)
                    runner.save_har(str(out/f'{args.network_name}.har'))
                    report.update(status='PARSED_NOT_COMPILED', stage='parse_complete')
    except Exception as error:
        report.update(status='ERROR', error_type=type(error).__name__, error=str(error))
        (out/'traceback.txt').write_text(traceback.format_exc())
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if report['status'] != 'PARSED_NOT_COMPILED':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
