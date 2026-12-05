"""Causal diagnostic of RF-DETR encoder TopK changes across CPU runtimes.

Replaying ONNX indices in PyTorch is a diagnostic only, never a deployment fix.
Does not modify the trained checkpoint or the original exported model.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import json

from run_rfdetr import ROOT, model_environment, file_hash, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=3)
    args = p.parse_args()
    if not 1 <= args.limit <= 100:
        p.error('limit must be 1..100')
    model_environment()
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from rfdetr import RFDETRNano
    import torchvision.transforms.functional as F
    from PIL import Image

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    out = ROOT/'artifacts/rfdetr-topk-diagnostic'
    out.mkdir(parents=True, exist_ok=True)
    original = ROOT/'models/rfdetr-nano-onnx/rfdetr-nano.onnx'
    graph = onnx.shape_inference.infer_shapes(onnx.load(original))
    nodes = [n for n in graph.graph.node if n.op_type == 'TopK']
    if len(nodes) != 1:
        raise ValueError('This pinned diagnostic expects exactly one encoder TopK')
    node = nodes[0]
    value_infos = {v.name: v for v in graph.graph.value_info}
    for name in [node.input[0], node.output[1]]:
        graph.graph.output.append(deepcopy(value_infos[name]))
    onnx.checker.check_model(graph)
    debug_path = out/'debug-topk.onnx'
    onnx.save(graph, debug_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(debug_path), options, providers=['CPUExecutionProvider'])
    model = RFDETRNano(device='cpu')
    core = model.model.model.eval()
    normal_select = core.transformer.select_top_rows
    captured = {}

    def select(scores, k):
        indices = torch.topk(scores, k, dim=1)[1]
        captured['scores'] = scores.detach().numpy().copy()
        captured['indices'] = indices.detach().numpy().copy()
        return lambda rows: torch.gather(rows, 1, indices.unsqueeze(-1).expand(-1, -1, rows.shape[-1]))

    manifest = json.loads((ROOT/'datasets/coco2017/evaluation100.json').read_text())
    report = {'onnx_sha256': file_hash(original), 'checkpoint_sha256': file_hash(model.model_config.pretrain_weights),
              'torch': torch.__version__, 'onnxruntime': ort.__version__, 'rtol': 1e-3, 'atol': 1e-4,
              'topk_node': node.name, 'checks': [],
              'limitations': 'Forced indices isolate a cause only. They are image-dependent and are not an inference solution.'}
    for item in manifest['images'][:args.limit]:
        with Image.open(ROOT/item['relative_path']) as image:
            tensor = F.to_tensor(image.convert('RGB'))
        tensor = F.resize(tensor, [384, 384], antialias=False)
        tensor = F.normalize(tensor, model.means, model.stds).unsqueeze(0).contiguous()
        with torch.inference_mode():
            core.transformer.select_top_rows = select
            native = core(tensor)
            values = session.run(None, {'input': tensor.numpy()})
            named = dict(zip([x.name for x in session.get_outputs()], values))
            actual_indices = named[node.output[1]]
            actual_scores = named[node.input[0]]

            def force_indices(scores, k):
                indices = torch.from_numpy(actual_indices.copy()).to(device=scores.device)
                assert indices.shape[1] == k
                return lambda rows: torch.gather(rows, 1, indices.unsqueeze(-1).expand(-1, -1, rows.shape[-1]))

            core.transformer.select_top_rows = force_indices
            replay = core(tensor)
            core.transformer.select_top_rows = normal_select
        ordered = np.sort(captured['scores'][0])[::-1]
        k = actual_indices.shape[1]
        check = {'image_id': item['image_id'], 'topk': k,
            'scores_max_abs_error': float(np.abs(captured['scores']-actual_scores).max()),
            'changed_index_positions': int(np.count_nonzero(captured['indices'] != actual_indices)),
            'different_selected_tokens': len(set(captured['indices'][0]) ^ set(actual_indices[0])),
            'native_cutoff_gap': float(ordered[k-1]-ordered[k]) if len(ordered)>k else None,
            'outputs': []}
        for oname, tname in [('dets','pred_boxes'), ('labels','pred_logits')]:
            expected = native[tname].numpy()
            forced = replay[tname].numpy()
            actual = named[oname]
            check['outputs'].append({'output': oname,
                'native_max_abs_error': float(np.abs(expected-actual).max()),
                'same_indices_max_abs_error': float(np.abs(forced-actual).max()),
                'native_allclose': bool(np.allclose(expected, actual, rtol=1e-3, atol=1e-4)),
                'same_indices_allclose': bool(np.allclose(forced, actual, rtol=1e-3, atol=1e-4))})
        report['checks'].append(check)
        print(json.dumps(check), flush=True)
    report['same_indices_all_pass'] = all(c['same_indices_allclose'] for r in report['checks'] for c in r['outputs'])
    save_json(out/'report.json', report)


if __name__ == '__main__':
    main()
