"""Extract a real RF-DETR patch-projection/CPU-remainder split and test float parity.

This conservative first boundary is not claimed to be optimal or Hailo-supported.
It preserves the original graph and uses a complete frontier, including all consumers.
"""
import argparse
import json
from pathlib import Path
import sys

from run_rfdetr import ROOT, file_hash, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-images', type=int, default=100)
    args = p.parse_args()
    if not 1 <= args.check_images <= 100:
        p.error('check-images must be 1..100')
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import torchvision.transforms.functional as F
    from PIL import Image

    sys.path.insert(0, str(ROOT/'src'))
    from hailo_project.graph import split_model, audit_model
    source = ROOT/'models/rfdetr-nano-onnx/rfdetr-nano.onnx'
    graph = onnx.load(source)
    convs = [n for n in graph.graph.node if n.op_type == 'Conv']
    node = convs[0]
    if 'patch_embeddings/projection/Conv' not in node.name:
        raise ValueError('Pinned patch-projection boundary was not found')
    output = ROOT/'models/rfdetr-patch-split'
    report_dir = ROOT/'artifacts/rfdetr-patch-split'
    report_dir.mkdir(parents=True, exist_ok=True)
    contract = split_model(source, list(node.output), output)
    inventories = {name: audit_model(output/f'{name}.onnx', report_dir/f'{name}-audit')
                   for name in ['front', 'back']}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    sessions = {name: ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
                for name, path in [('full',source),('front',output/'front.onnx'),('back',output/'back.onnx')]}
    manifest = json.loads((ROOT/'datasets/coco2017/evaluation100.json').read_text())
    checks = []
    boundary_info = []
    for index, item in enumerate(manifest['images'][:args.check_images]):
        with Image.open(ROOT/item['relative_path']) as image:
            tensor = F.to_tensor(image.convert('RGB'))
        tensor = F.normalize(F.resize(tensor,[384,384],antialias=False),
                             [0.485,0.456,0.406],[0.229,0.224,0.225]).unsqueeze(0).numpy()
        expected = sessions['full'].run(None, {'input': tensor})
        features = sessions['front'].run(None, {'input': tensor})
        feeds = {value.name: array for value,array in zip(sessions['front'].get_outputs(),features)}
        if not boundary_info:
            boundary_info = [{'name': k, 'shape': list(v.shape), 'dtype': str(v.dtype), 'bytes': v.nbytes}
                             for k,v in feeds.items()]
        actual = sessions['back'].run(None,feeds)
        for info, ref, split in zip(sessions['full'].get_outputs(), expected, actual):
            checks.append({'image_id': item['image_id'], 'output': info.name,
                'allclose': bool(np.allclose(ref, split,rtol=1e-3,atol=1e-4)),
                'max_abs_error': float(np.abs(ref-split).max())})
        print(f'{index+1}/{args.check_images}: COCO {item["image_id"]}',flush=True)
    report = {'status': 'PASS' if all(c['allclose'] for c in checks) else 'NUMERICAL_MISMATCH',
        'stage': 'CPU_FLOAT_SPLIT_VALIDATION', 'source_onnx_sha256': file_hash(source),
        'front_sha256': file_hash(output/'front.onnx'), 'back_sha256': file_hash(output/'back.onnx'),
        'boundary': boundary_info, 'contract': contract,
        'input_bytes': 1*3*384*384*4, 'boundary_bytes': sum(x['bytes'] for x in boundary_info),
        'front_operator_counts': inventories['front']['operator_counts'],
        'front_nodes': inventories['front']['node_count_including_nested_graphs'],
        'back_nodes': inventories['back']['node_count_including_nested_graphs'],
        'image_count': args.check_images, 'onnxruntime': ort.__version__,
        'rtol': 1e-3, 'atol': 1e-4, 'checks': checks,
        'limitations': 'Both parts run float on CPU. No DFC parse/compile, INT8 validation, Hailo execution or speedup claim. The first convolution is a conservative boundary, not an optimal split.'}
    save_json(report_dir/'summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
    if report['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
