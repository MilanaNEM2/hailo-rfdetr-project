"""Export the pinned RF-DETR Nano and verify raw float outputs against PyTorch."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import traceback

from run_rfdetr import ROOT, file_hash, model_environment, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='models/rfdetr-nano-onnx')
    parser.add_argument('--report-dir', default='artifacts/rfdetr-nano-export')
    parser.add_argument('--check-images', type=int, default=3)
    args = parser.parse_args()
    model_environment()
    import os
    os.chdir(ROOT)
    import numpy as np
    import torch
    import torchvision.transforms.functional as F
    import onnxruntime as ort
    from PIL import Image
    from rfdetr import RFDETRNano

    sys.path.insert(0, str(ROOT/'src'))
    from hailo_project.graph import audit_model
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    report_dir, output = Path(args.report_dir), Path(args.output_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'model': 'RFDETRNano',
              'rfdetr': importlib.metadata.version('rfdetr'), 'torch': torch.__version__,
              'stage': 'load', 'status': 'RUNNING', 'device': 'cpu', 'precision': 'float32',
              'export_parameters': {'opset_version': 17, 'batch_size': 1, 'dynamic_batch': False},
              'comparison_scope': 'Strict ordered raw-output equality. TopK rank changes can fail this check without measurable task-level AP degradation; use diagnose_rfdetr_topk.py and evaluate_rfdetr_onnx.py separately.',
              'limitations': 'CPU float ONNX only; no Hailo compilation or INT8 verification'}
    try:
        print('Loading the same Nano checkpoint for ONNX export...', flush=True)
        model = RFDETRNano(device='cpu')
        report['checkpoint_sha256'] = file_hash(model.model_config.pretrain_weights)
        model.model.model.eval()
        report['stage'] = 'export'
        start = time.perf_counter()
        path = model.export(output_dir=str(output), opset_version=17, batch_size=1,
                            dynamic_batch=False, verbose=False, format='onnx')
        path = Path(path)
        report.update({'onnx_file': path.as_posix(), 'onnx_sha256': file_hash(path),
                       'export_seconds': time.perf_counter()-start})
        report['stage'] = 'operator_inventory'
        summary = audit_model(path, report_dir/'audit')
        report['node_count'] = summary['node_count_including_nested_graphs']
        report['operator_counts'] = summary['operator_counts']
        report['stage'] = 'onnxruntime_validation'
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        report['onnxruntime'] = ort.__version__
        manifest = json.loads((ROOT/'datasets/coco2017/evaluation100.json').read_text(encoding='utf-8'))
        checks = []
        permutation_checks = []
        # Explicit semantic map from the pinned RF-DETR detection exporter, not positional matching.
        expected_output_keys = {'dets': 'pred_boxes', 'labels': 'pred_logits'}
        if {x.name for x in session.get_outputs()} != set(expected_output_keys):
            raise ValueError('Export output names differ from pinned detection semantics')
        for item in manifest['images'][:args.check_images]:
            with Image.open(ROOT/item['relative_path']) as image:
                tensor = F.to_tensor(image.convert('RGB'))
            # Match the pinned model.predict CPU path: tensor bilinear resize, antialias=False.
            resolution = model.model_config.resolution
            tensor = F.resize(tensor, [resolution, resolution], antialias=False)
            tensor = F.normalize(tensor, model.means, model.stds).unsqueeze(0).contiguous()
            with torch.inference_mode():
                raw = model.model.model(tensor)
            arrays = tensor.numpy()
            actual = session.run(None, {session.get_inputs()[0].name: arrays})
            # DETR queries form an unordered set. Diagnose TopK ordering changes separately;
            # keep the strict ordered-output verdict above as the primary export check.
            from scipy.optimize import linear_sum_assignment
            named_actual = dict(zip([x.name for x in session.get_outputs()], actual))
            boxes = raw['pred_boxes'].detach().cpu().numpy()[0]
            logits = raw['pred_logits'].detach().cpu().numpy()[0]
            distances = np.abs(boxes[:, None, :] - named_actual['dets'][0][None, :, :]).sum(axis=2)
            rows, cols = linear_sum_assignment(distances)
            permutation_checks.append({'image_id': item['image_id'],
                'reordered_queries': int(np.count_nonzero(rows != cols)),
                'boxes_max_abs_error_after_assignment': float(np.abs(boxes[rows]-named_actual['dets'][0][cols]).max()),
                'logits_max_abs_error_after_assignment': float(np.abs(logits[rows]-named_actual['labels'][0][cols]).max())})
            np.savez(report_dir/f'input-{item["image_id"]}.npz', **{session.get_inputs()[0].name: arrays})
            for meta, values in zip(session.get_outputs(), actual):
                expected = raw[expected_output_keys[meta.name]].detach().cpu().numpy()
                same_shape = expected.shape == values.shape
                finite = bool(np.isfinite(expected).all() and np.isfinite(values).all())
                close = bool(same_shape and finite and np.allclose(expected, values, rtol=1e-3, atol=1e-4))
                checks.append({'image_id': item['image_id'], 'output': meta.name,
                               'shape': list(values.shape), 'allclose': close,
                               'max_abs_error': float(np.max(np.abs(expected-values))) if same_shape and finite else None})
            print(f'Raw-output comparison complete: COCO {item["image_id"]}', flush=True)
        report['raw_checks'] = checks
        report['query_assignment_diagnostics'] = permutation_checks
        report['tolerances'] = {'rtol': 1e-3, 'atol': 1e-4}
        report['preprocessing'] = {'color': 'RGB', 'range': '[0,1]', 'resize': 'bilinear antialias=False',
                                   'mean': model.means, 'std': model.stds}
        report['status'] = 'PASS' if checks and all(c['allclose'] for c in checks) else 'NUMERICAL_MISMATCH'
        report['stage'] = 'complete'
    except Exception as error:
        report['status'] = 'FAIL'
        report['error_type'] = type(error).__name__
        report['error'] = str(error)
        (report_dir/'traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        traceback.print_exc()
    finally:
        save_json(report_dir/'export-report.json', report)
        print(json.dumps(report, indent=2), flush=True)
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
