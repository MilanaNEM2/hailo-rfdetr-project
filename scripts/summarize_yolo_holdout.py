"""Evaluate merged YOLO predictions once on the same 200-image RF-DETR holdout."""
import csv
import json
from pathlib import Path
import shutil
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from run_hailo_yolo import ROOT,sha


def main():
    manifest_path=ROOT/'datasets/coco2017/holdout200.json';manifest=json.loads(manifest_path.read_text())
    root=ROOT/'artifacts/yolov8n-holdout200';out=ROOT/'experiments/yolov8n-holdout200';out.mkdir(exist_ok=True)
    seen=[];predictions=[];rows=[];samples=[];reports=[]
    for start in range(0,200,50):
        directory=root/f'chunk{start:03d}';r=json.loads((directory/'workload/summary.json').read_text())
        guard=json.loads((directory/'guard/guard-summary.json').read_text())
        if r['status']!='COMPLETE' or guard['status']!='COMPLETE':raise ValueError('Incomplete YOLO run')
        expected=[i['image_id'] for i in manifest['images'][start:start+50]]
        if r['image_ids']!=expected or r['manifest_sha256']!=sha(manifest_path):raise ValueError('Wrong YOLO images')
        if reports and r['hef_sha256']!=reports[0]['hef_sha256']:raise ValueError('HEF changed')
        seen.extend(r['image_ids']);reports.append(r)
        predictions.extend(json.loads((directory/'workload/predictions.coco.json').read_text()))
        with (directory/'workload/per-image.csv').open() as f:
            rows.extend({k:float(v) if k.endswith('_ms') else int(v) for k,v in row.items()} for row in csv.DictReader(f))
        samples.extend(json.loads(line) for line in (directory/'guard/telemetry.jsonl').read_text().splitlines())
        dest=out/directory.name;dest.mkdir(exist_ok=True)
        for source,name in [(directory/'guard/guard-summary.json','guard-summary.json'),
                            (directory/'guard/telemetry.jsonl','telemetry.jsonl'),
                            (directory/'workload/summary.json','workload-summary.json')]:shutil.copy2(source,dest/name)
    if seen!=[i['image_id'] for i in manifest['images']] or len(rows)!=200:raise ValueError('Incomplete image coverage')
    if [r['image_id'] for r in rows]!=seen:raise ValueError('Timing coverage/order mismatch')
    gt_path=ROOT/manifest['subset_annotations'];assert sha(gt_path)==manifest['subset_annotations_sha256']
    gt=COCO(str(gt_path));ev=COCOeval(gt,gt.loadRes(predictions),'bbox');ev.params.imgIds=seen
    ev.evaluate();ev.accumulate();ev.summarize()
    timing={k:dict(mean=float(np.mean([r[k] for r in rows])),median=float(np.median([r[k] for r in rows])),
                   p95=float(np.percentile([r[k] for r in rows],95)))
            for k in ['preprocess_ms','infer_api_ms','decode_ms','infer_decode_ms','total_ms']}
    result=dict(status='COMPLETE',model='Vendor-precompiled YOLOv8n',image_count=200,
        image_ids=seen,manifest_sha256=sha(manifest_path),hef_sha256=reports[0]['hef_sha256'],
        hef_source=reports[0]['hef_source'],input_shape=reports[0]['input_shape'],
        ap50_95=float(ev.stats[0]),ap50=float(ev.stats[1]),ap75=float(ev.stats[2]),timing_ms=timing,
        maximum_observed_c={k:max(s[k] for s in samples) for k in ['cpu_c','npu0_c','npu1_c']},
        nms_score_threshold=.001,nms_iou_threshold=.7,warmups_per_chunk=2,chunk_size=50,
        timing_scope='infer_decode excludes RGB loading and letterbox; total adds letterbox. Both exclude JPEG IO, drawing, loading, warmups and guard rest. infer API includes transfers, runtime and NMS.',
        limitations='Same device and200images as RF-DETR, but different model and native resolution/resize. This is a deployment tradeoff, not a controlled RF-DETR NPU speedup. Power not measured.',raw_rows=rows)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'predictions.coco.json').write_text(json.dumps(predictions))
    with (out/'per-image.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k not in ['raw_rows','image_ids']},indent=2))


if __name__=='__main__':main()
