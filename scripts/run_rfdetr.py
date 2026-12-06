"""Run pretrained RF-DETR Nano on the fixed local COCO subset using CPU.

Use the separate .venv-rfdetr environment. No training or Hailo execution.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time


ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def model_environment():
    # Keep model/cache downloads inside ignored project directories.
    os.environ['RF_HOME'] = str(ROOT/'models')
    os.environ['HF_HOME'] = str(ROOT/'artifacts/cache/huggingface')
    os.environ['TORCH_HOME'] = str(ROOT/'artifacts/cache/torch')
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['DO_NOT_TRACK'] = '1'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='datasets/coco2017/evaluation100.json')
    parser.add_argument('--output-dir', default='artifacts/rfdetr-nano-cpu')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--score-threshold', type=float, default=0.001)
    parser.add_argument('--visual-threshold', type=float, default=0.4)
    args = parser.parse_args()
    if args.limit < 1 or args.threads < 1 or not 0 <= args.score_threshold <= args.visual_threshold <= 1:
        parser.error('Invalid count, thread count or confidence thresholds')
    os.chdir(ROOT)
    model_environment()
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageOps
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from rfdetr import RFDETRNano

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('purpose') not in {'evaluation','held-out final evaluation'} or manifest.get('split') != 'val2017':
        raise ValueError('Use a val2017 evaluation manifest, never the calibration list')
    images = manifest['images'][:args.limit]
    output = Path(args.output_dir)
    (output/'annotated').mkdir(parents=True, exist_ok=True)
    ground_truth_path = Path(manifest['subset_annotations'])
    if file_hash(ground_truth_path) != manifest['subset_annotations_sha256']:
        raise ValueError('Ground-truth checksum differs from the frozen manifest')
    ground_truth = COCO(str(ground_truth_path))
    categories = {item['name']: item['id'] for item in ground_truth.dataset['categories']}
    print('Loading RF-DETR Nano COCO weights on CPU...', flush=True)
    start = time.perf_counter()
    model = RFDETRNano(device='cpu')
    model_load_seconds = time.perf_counter()-start
    checkpoint = Path(model.model_config.pretrain_weights)
    print(f'Model loaded in {model_load_seconds:.1f}s; checkpoint: {checkpoint.name}', flush=True)
    # Warm-up includes preprocessing/forward/postprocessing but is excluded from timings.
    with Image.open(images[0]['relative_path']) as first:
        first = first.convert('RGB')
        with torch.inference_mode():
            model.predict(first, threshold=args.score_threshold)
            model.predict(first, threshold=args.score_threshold)
    predictions, rows = [], []
    for index, item in enumerate(images):
        path = Path(item['relative_path'])
        if file_hash(path) != item['sha256']:
            raise ValueError(f'Image checksum mismatch: {path}')
        with Image.open(path) as opened:
            image = opened.convert('RGB')
        start = time.perf_counter()
        with torch.inference_mode():
            detections = model.predict(image, threshold=args.score_threshold)
        elapsed_ms = (time.perf_counter()-start)*1000
        labels = detections.data.get('class_name')
        if labels is None or len(labels) != len(detections):
            raise ValueError('Expected explicit class_name metadata from pinned RF-DETR; do not guess class IDs')
        drawing = image.copy()
        draw = ImageDraw.Draw(drawing)
        kept, shown, invalid_slots = 0, 0, 0
        for box, score, label in zip(detections.xyxy, detections.confidence, labels):
            label = str(label)
            if label in {'', '__background__'}:
                invalid_slots += 1
                continue
            if label not in categories:
                raise ValueError(f'Predicted class name has no COCO category: {label!r}')
            x1, y1, x2, y2 = [float(v) for v in box]
            score = float(score)
            if not all(np.isfinite([x1, y1, x2, y2, score])) or x2 < x1 or y2 < y1:
                raise ValueError('Invalid predicted box or confidence')
            predictions.append({'image_id': item['image_id'], 'category_id': categories[label],
                                'bbox': [x1, y1, x2-x1, y2-y1], 'score': score})
            kept += 1
            if score >= args.visual_threshold:
                shown += 1
                # Clamp drawing only; retain native coordinates for COCO evaluation.
                x1, x2 = max(0, min(image.width-1, x1)), max(0, min(image.width-1, x2))
                y1, y2 = max(0, min(image.height-1, y1)), max(0, min(image.height-1, y2))
                draw.rectangle([x1, y1, x2, y2], outline='#ff4050', width=3)
                text = f'{label} {score:.2f}'
                label_y = max(0, y1-16)
                draw.text((x1+2, label_y), text, fill='white', stroke_width=1, stroke_fill='black')
        drawing.save(output/'annotated'/item['file_name'], quality=90)
        rows.append({'image_id': item['image_id'], 'file_name': item['file_name'],
                     'predict_ms': elapsed_ms, 'detections_for_ap': kept,
                     'detections_shown': shown, 'unused_or_background_slots_filtered': invalid_slots})
        # Persist predictions incrementally so interrupted CPU work is not mistaken for completion.
        save_json(output/'predictions.partial.json', predictions)
        print(f'[{index+1}/{len(images)}] {item["file_name"]}: {elapsed_ms:.1f} ms, {shown} visible detections', flush=True)
    save_json(output/'predictions.coco.json', predictions)
    with (output/'per-image.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not predictions:
        raise ValueError('No predictions generated; investigate before computing COCO AP')
    evaluator = COCOeval(ground_truth, ground_truth.loadRes(predictions), 'bbox')
    evaluator.params.imgIds = [item['image_id'] for item in images]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    times = np.array([row['predict_ms'] for row in rows])
    record = {'status': 'COMPLETE', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'model': 'RFDETRNano', 'device': 'cpu', 'precision': 'float32',
              'rfdetr': importlib.metadata.version('rfdetr'), 'torch': torch.__version__,
              'torchvision': importlib.metadata.version('torchvision'), 'python': platform.python_version(),
              'os': platform.platform(), 'logical_cpu_count': os.cpu_count(), 'intra_op_threads': args.threads,
              'batch_size': 1, 'resolution': model.model_config.resolution,
              'checkpoint_file': checkpoint.name, 'checkpoint_sha256': file_hash(checkpoint),
              'model_load_seconds_excluded': model_load_seconds, 'warmup_calls_excluded': 2,
              'manifest': args.manifest, 'manifest_sha256': file_hash(manifest_path),
              'image_count': len(images), 'image_ids': [item['image_id'] for item in images],
              'score_threshold_for_ap': args.score_threshold, 'visual_threshold': args.visual_threshold,
              'class_mapping': 'returned class_name -> official COCO category name -> sparse category_id',
              'coco_bbox_ap_50_95': float(evaluator.stats[0]), 'coco_bbox_ap50': float(evaluator.stats[1]),
              'coco_bbox_ap75': float(evaluator.stats[2]), 'coco_stats': evaluator.stats.tolist(),
              'latency_ms': {'mean': float(times.mean()), 'median': float(np.median(times)),
                             'p95': float(np.percentile(times, 95)), 'minimum': float(times.min()), 'maximum': float(times.max())},
              'timing_scope': 'model.predict on decoded RGB PIL image: preprocessing + float forward + postprocessing; excludes file IO, drawing and model loading',
              'limitations': 'Development subset of COCO val2017, not full benchmark. Laptop CPU only; no Hailo, power, PCIe or INT8 evaluation.'}
    save_json(output/'summary.json', record)
    contact = Image.new('RGB', (1200, 880), 'white')
    contact_draw = ImageDraw.Draw(contact)
    for index, item in enumerate(images[:20]):
        with Image.open(output/'annotated'/item['file_name']) as picture:
            picture = ImageOps.contain(picture.convert('RGB'), (230, 180))
        x, y = (index%5)*240+5, (index//5)*220+5
        contact.paste(picture, (x, y))
        contact_draw.text((x, y+184), f'COCO {item["image_id"]}', fill='black')
        contact_draw.text((x, y+201), f'RF-DETR Nano | conf >= {args.visual_threshold}', fill='black')
    contact.save(output/'predictions-preview.jpg', quality=90)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    main()
