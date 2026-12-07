"""Evaluate a COCO YOLO HEF on the fixed image list using real Hailo hardware.

Requires HailoRT 4.23, a HAILO8 HEF with 80-class BY_CLASS NMS, Pillow,
NumPy and pycocotools. This is a sequential batch-1 baseline, not RF-DETR.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def letterbox(image, height, width):
    """Centered RGB letterbox; return exact integer resize/padding geometry."""
    w, h = image.size
    scale = min(width/w, height/h)
    nw, nh = round(w*scale), round(h*scale)
    left, top = (width-nw)//2, (height-nh)//2
    canvas = Image.new('RGB', (width, height), (114, 114, 114))
    canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (left, top))
    return np.array(canvas, dtype=np.uint8, copy=True)[None], (nw/w, nh/h, left, top)


def decode(classes, ids, image_id, original_size, input_size, geometry, threshold):
    """Hailo NMS rows are [ymin,xmin,ymax,xmax,score], normalized to input."""
    if len(classes) != len(ids):
        raise ValueError(f'Expected {len(ids)} COCO classes, received {len(classes)}')
    width, height = original_size
    ih, iw = input_size
    sx, sy, left, top = geometry
    predictions = []
    for category_id, rows in zip(ids, classes):
        for row in rows:
            if len(row) != 5 or not np.isfinite(row).all():
                raise ValueError('Invalid Hailo NMS row')
            ymin, xmin, ymax, xmax, score = map(float, row)
            if score < threshold:
                continue
            x1, x2 = np.clip([(xmin*iw-left)/sx, (xmax*iw-left)/sx], 0, width)
            y1, y2 = np.clip([(ymin*ih-top)/sy, (ymax*ih-top)/sy], 0, height)
            if x2 > x1 and y2 > y1:
                predictions.append({'image_id': image_id, 'category_id': category_id,
                    'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)], 'score': score})
    return predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hef', default='models/yolov8n-hailo8-v2.16.0.hef')
    p.add_argument('--limit', type=int, default=100)
    p.add_argument('--output-dir', default='artifacts/yolov8n-hailo8')
    p.add_argument('--score-threshold', type=float, default=0.001)
    p.add_argument('--manifest',default='datasets/coco2017/evaluation100.json')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--skip-render',action='store_true')
    p.add_argument('--skip-metrics',action='store_true')
    p.add_argument('--allow-unguarded',action='store_true')
    args = p.parse_args()
    if not 1 <= args.limit <= 200 or not 0 < args.score_threshold < 1:
        p.error('limit must be 1..200 and threshold between zero and one')
    if os.environ.get('HAILO_GUARDED_RUN')!='1' and not args.allow_unguarded:
        p.error('Wrap workload in scripts/guarded_run.py')
    import hailo_platform as hp
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    manifest_path = ROOT/args.manifest
    manifest = json.loads(manifest_path.read_text())
    gt_path = ROOT/manifest['subset_annotations']
    assert sha(gt_path) == manifest['subset_annotations_sha256']
    gt = COCO(str(gt_path))
    category_ids = sorted(gt.cats)
    assert len(category_ids) == 80, 'Use the full official 80-category ID table'
    if args.start<0 or args.start+args.limit>len(manifest['images']):p.error('Chunk outside manifest')
    images = manifest['images'][args.start:args.start+args.limit]
    out = ROOT/args.output_dir
    (out/'annotated').mkdir(parents=True, exist_ok=True)
    hef_path = ROOT/args.hef
    hef = hp.HEF(str(hef_path))
    ins, outs = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
    if len(ins) != 1 or len(outs) != 1 or outs[0].format.order != hp.FormatOrder.HAILO_NMS_BY_CLASS:
        raise ValueError('Requires one RGB input and one HAILO_NMS_BY_CLASS output')
    ih, iw, channels = ins[0].shape
    assert channels == 3
    predictions, timings = [], []
    telemetry = lambda: {cmd: subprocess.check_output(['vcgencmd', cmd], text=True).strip()
                         for cmd in ['measure_temp', 'get_throttled']}
    before = telemetry()
    with hp.VDevice() as device:
        cfg = hp.ConfigureParams.create_from_hef(hef, interface=hp.HailoStreamInterface.PCIe)
        group = device.configure(hef, cfg)[0]
        ip = hp.InputVStreamParams.make(group, quantized=True, format_type=hp.FormatType.UINT8)
        op = hp.OutputVStreamParams.make(group, quantized=False, format_type=hp.FormatType.FLOAT32)
        with hp.InferVStreams(group, ip, op) as pipeline:
            pipeline.set_nms_score_threshold(args.score_threshold)
            pipeline.set_nms_iou_threshold(0.7)
            with group.activate(group.create_params()):
                with Image.open(ROOT/images[0]['relative_path']) as image:
                    warmup, _ = letterbox(image.convert('RGB'), ih, iw)
                for _ in range(2):
                    pipeline.infer({ins[0].name: warmup})
                for index, item in enumerate(images):
                    path = ROOT/item['relative_path']
                    assert sha(path) == item['sha256'], path
                    with Image.open(path) as source:
                        image = source.convert('RGB')
                    start = time.perf_counter()
                    array, geometry = letterbox(image, ih, iw)
                    prepared = time.perf_counter()
                    result = pipeline.infer({ins[0].name: array})[outs[0].name]
                    inferred = time.perf_counter()
                    found = decode(result[0], category_ids, item['image_id'], image.size,
                                   (ih, iw), geometry, args.score_threshold)
                    end = time.perf_counter()
                    predictions.extend(found)
                    timings.append({'image_id': item['image_id'], 'preprocess_ms': (prepared-start)*1000,
                        'infer_api_ms': (inferred-prepared)*1000, 'decode_ms': (end-inferred)*1000,
                        'infer_decode_ms':(end-prepared)*1000,
                        'total_ms': (end-start)*1000, 'detections': len(found)})
                    (out/'checkpoint.json').write_text(json.dumps({'status':'PARTIAL','timings':timings,'predictions':predictions}))
                    if args.skip_render:continue
                    draw = ImageDraw.Draw(image)
                    for det in found:
                        if det['score'] >= 0.4:
                            x, y, w, h = det['bbox']
                            draw.rectangle((x, y, x+w, y+h), outline='red', width=2)
                            draw.text((x, max(0, y-12)), f"{gt.cats[det['category_id']]['name']} {det['score']:.2f}", fill='red')
                    image.save(out/'annotated'/item['file_name'])
                    print(f"{index+1}/{len(images)} COCO {item['image_id']}: {timings[-1]['total_ms']:.2f} ms", flush=True)
    prediction_path = out/'predictions.coco.json'
    prediction_path.write_text(json.dumps(predictions, allow_nan=False))
    stats=[None]*3
    if not args.skip_metrics:
        evaluation = COCOeval(gt, gt.loadRes(str(prediction_path)), 'bbox')
        evaluation.params.imgIds = [x['image_id'] for x in images]
        evaluation.evaluate(); evaluation.accumulate(); evaluation.summarize()
        stats=evaluation.stats
    with (out/'per-image.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader(); writer.writerows(timings)
    metrics = {key: {'mean': float(np.mean([r[key] for r in timings])),
                     'median': float(np.median([r[key] for r in timings])),
                     'p95': float(np.percentile([r[key] for r in timings], 95))}
               for key in ['preprocess_ms', 'infer_api_ms', 'decode_ms', 'infer_decode_ms','total_ms']}
    report = {'status': 'COMPLETE', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'model': 'YOLOv8n', 'hef': args.hef, 'hef_sha256': sha(hef_path),
        'hef_source': 'Hailo Model Zoo Compiled/v2.16.0/hailo8/yolov8n.hef',
        'hailort': hp.__version__, 'python': platform.python_version(), 'architecture': platform.machine(),
        'input_shape': [1, ih, iw, channels], 'input_format': 'RGB NHWC uint8 0..255',
        'preprocess': 'centered letterbox; Pillow bilinear; padding114; exact rounded resize geometry',
        'batch_size': 1, 'warmup_excluded': 2, 'nms_score_threshold': args.score_threshold,
        'nms_iou_threshold': 0.7, 'nms_max_per_class': 100, 'visual_threshold': 0.4,
        'manifest_sha256': sha(manifest_path), 'image_count': len(images),
        'image_ids': [x['image_id'] for x in images], 'coco_bbox_ap_50_95': None if args.skip_metrics else float(stats[0]),
        'coco_bbox_ap50': None if args.skip_metrics else float(stats[1]), 'coco_bbox_ap75': None if args.skip_metrics else float(stats[2]),
        'timing_ms': metrics, 'telemetry_before': before, 'telemetry_after': telemetry(),
        'timing_scope': 'Decoded RGB image through letterbox, Hailo infer API and box conversion; excludes disk IO/drawing/loading. infer_api includes PCIe, HailoRT and NMS, not pure NPU time.',
        'limitations': 'COCO subset; vendor-precompiled YOLO. Different native input resolution/preprocessing from RF-DETR. infer+decode excludes preprocessing; total includes it. Power not measured.'}
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if args.skip_render:
        print(json.dumps(report,indent=2));return
    sheet = Image.new('RGB', (1200, 900), 'white')
    for index, item in enumerate(images[:20]):
        with Image.open(out/'annotated'/item['file_name']) as im:
            thumb = ImageOps.contain(im, (235, 190))
            x, y = (index%5)*240, (index//5)*225
            sheet.paste(thumb, (x, y))
            ImageDraw.Draw(sheet).text((x, y+195), f"COCO {item['image_id']} YOLOv8n Hailo-8", fill='black')
    sheet.save(out/'predictions-preview.jpg')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
