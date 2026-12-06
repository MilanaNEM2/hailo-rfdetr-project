"""Compare unmodified PyTorch and ONNX RF-DETR on the frozen COCO100 set.

Both raw outputs use the same pinned RF-DETR postprocessor and class-name map.
Raw allclose and task-level AP are separate measurements, not interchangeable gates.
"""
import argparse
import json
from pathlib import Path
import time

from run_rfdetr import ROOT, file_hash, model_environment, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=100)
    p.add_argument('--onnx',default='models/rfdetr-nano-onnx/rfdetr-nano.onnx')
    p.add_argument('--output-dir',default='artifacts/rfdetr-onnx-evaluation')
    args = p.parse_args()
    if not 1 <= args.limit <= 100:
        p.error('limit must be 1..100')
    model_environment()
    import numpy as np
    import torch
    import torchvision.transforms.functional as F
    import onnxruntime as ort
    from PIL import Image, ImageDraw, ImageOps
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from rfdetr import RFDETRNano
    from rfdetr.utilities.class_names import prediction_labels

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    out = ROOT/args.output_dir
    (out/'annotated').mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT/'datasets/coco2017/evaluation100.json'
    manifest = json.loads(manifest_path.read_text())
    gt_path = ROOT/manifest['subset_annotations']
    assert file_hash(gt_path) == manifest['subset_annotations_sha256']
    gt = COCO(str(gt_path))
    categories = {v['name']: k for k, v in gt.cats.items()}
    model = RFDETRNano(device='cpu')
    core = model.model.model.eval()
    names = prediction_labels(model).class_id_to_name
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    onnx_path = ROOT/args.onnx
    session = ort.InferenceSession(str(onnx_path), options, providers=['CPUExecutionProvider'])
    if [v.name for v in session.get_outputs()] != ['dets', 'labels']:
        raise ValueError('Unrecognized output contract')
    predictions = {'native': [], 'onnx': []}
    checks = []
    for index, item in enumerate(manifest['images'][:args.limit]):
        assert file_hash(ROOT/item['relative_path']) == item['sha256']
        with Image.open(ROOT/item['relative_path']) as opened:
            image = opened.convert('RGB')
        tensor = F.normalize(F.resize(F.to_tensor(image), [384, 384], antialias=False),
                             model.means, model.stds).unsqueeze(0).contiguous()
        with torch.inference_mode():
            start = time.perf_counter()
            raw_native = core(tensor)
            native_forward_ms = (time.perf_counter()-start)*1000
            start = time.perf_counter()
            boxes, logits = session.run(None, {'input': tensor.numpy()})
            onnx_forward_ms = (time.perf_counter()-start)*1000
            raw_onnx = {'pred_boxes': torch.from_numpy(boxes), 'pred_logits': torch.from_numpy(logits)}
            check = {'image_id': item['image_id'], 'native_forward_ms': native_forward_ms,
                     'onnx_forward_ms': onnx_forward_ms}
            for key, actual in [('pred_boxes', boxes), ('pred_logits', logits)]:
                expected = raw_native[key].numpy()
                check[key] = {'allclose': bool(np.allclose(expected, actual, rtol=1e-3, atol=1e-4)),
                              'max_abs_error': float(np.abs(expected-actual).max())}
            checks.append(check)
            sizes = torch.tensor([[image.height, image.width]])
            for backend, raw in [('native', raw_native), ('onnx', raw_onnx)]:
                decoded = model.model.postprocess(raw, sizes, score_threshold=0.001)[0]
                draw = ImageDraw.Draw(image) if backend == 'onnx' else None
                for box, score, label in zip(decoded['boxes'], decoded['scores'], decoded['labels']):
                    name = names.get(int(label), '')
                    if name in {'', '__background__'}:
                        continue
                    category_id = categories[name]
                    x1, y1, x2, y2 = map(float, box)
                    predictions[backend].append({'image_id': item['image_id'], 'category_id': category_id,
                        'score': float(score), 'bbox': [x1, y1, max(0, x2-x1), max(0, y2-y1)]})
                    if draw is not None and float(score) >= 0.4:
                        draw.rectangle((x1, y1, x2, y2), outline='red', width=2)
                        draw.text((x1, max(0, y1-12)), f'{name} {float(score):.2f}', fill='red')
        image.save(out/'annotated'/item['file_name'])
        print(f'{index+1}/{args.limit}: {item["image_id"]}; raw boxes close={check["pred_boxes"]["allclose"]}', flush=True)
    metrics = {}
    for backend, rows in predictions.items():
        save_json(out/f'{backend}-predictions.coco.json', rows)
        ev = COCOeval(gt, gt.loadRes(rows), 'bbox')
        ev.params.imgIds = [x['image_id'] for x in manifest['images'][:args.limit]]
        ev.evaluate(); ev.accumulate(); ev.summarize()
        metrics[backend] = {'ap50_95': float(ev.stats[0]), 'ap50': float(ev.stats[1]), 'ap75': float(ev.stats[2])}
    report = {'status': 'MEASURED', 'model': 'RFDETRNano', 'rfdetr': '1.12.1',
        'torch': torch.__version__, 'onnxruntime': ort.__version__, 'onnx_sha256': file_hash(onnx_path),
        'checkpoint_sha256': file_hash(model.model_config.pretrain_weights),
        'ground_truth_sha256': file_hash(gt_path), 'image_count': args.limit,
        'image_ids': [x['image_id'] for x in manifest['images'][:args.limit]],
        'metrics': metrics, 'ap_delta_onnx_minus_native': metrics['onnx']['ap50_95']-metrics['native']['ap50_95'],
        'raw_rtol': 1e-3, 'raw_atol': 1e-4,
        'raw_close_image_count': sum(all(row[k]['allclose'] for k in ['pred_boxes','pred_logits']) for row in checks),
        'checks': checks,
        'limitations': 'Unmodified float CPU models. Small development set; raw equality is not claimed. Forward timings are diagnostic (no warmup), not a deployment speed benchmark. No Hailo compilation.'}
    save_json(out/'summary.json', report)
    sheet = Image.new('RGB', (1200, 900), 'white')
    for index, item in enumerate(manifest['images'][:min(args.limit, 20)]):
        with Image.open(out/'annotated'/item['file_name']) as im:
            x, y = index%5*240, index//5*225
            sheet.paste(ImageOps.contain(im, (235, 190)), (x,y))
            ImageDraw.Draw(sheet).text((x,y+195), f"COCO {item['image_id']} RF-DETR ONNX", fill='black')
    sheet.save(out/'predictions-preview.jpg')
    print(json.dumps({k:v for k,v in report.items() if k != 'checks'}, indent=2))


if __name__ == '__main__':
    main()
