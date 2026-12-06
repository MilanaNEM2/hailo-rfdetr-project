"""Validate complete guarded holdout chunks and compute whole-set COCO AP and timing."""
import json
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from run_rfdetr_hybrid import ROOT,sha


def main():
    config_path=ROOT/'experiments/final-evaluation/frozen-config.json'
    config=json.loads(config_path.read_text())
    manifest_path=ROOT/config['manifest'];manifest=json.loads(manifest_path.read_text())
    if sha(manifest_path)!=config['manifest_sha256']:raise ValueError('Manifest changed')
    root=ROOT/'artifacts/rfdetr-final-holdout'
    if (root/'frozen-config-sha256.txt').read_text().strip()!=sha(config_path):raise ValueError('Configuration changed')
    expected=[i['image_id'] for i in manifest['images']];seen=[];rows=[];telemetry=[]
    predictions={m:[] for m in ['original','dual']}
    size=config['chunk_size']
    for start in range(0,len(expected),size):
        directory=root/f'chunk{start:03d}'
        guard=json.loads((directory/'guard/guard-summary.json').read_text())
        report=json.loads((directory/'workload/summary.json').read_text())
        if guard['status']!='COMPLETE' or report['status']!='COMPLETE':raise ValueError('Stopped/incomplete chunk')
        if report['image_ids']!=expected[start:start+size] or report['manifest_sha256']!=config['manifest_sha256']:
            raise ValueError('Wrong chunk images/manifest')
        if report['input_sha256']!=config['inputs_sha256'] or report['scheduler']!=config['scheduler']:
            raise ValueError('Changed inputs/scheduler')
        if report['hashes']!=config['runtime_hashes']:raise ValueError('Runtime model hashes changed')
        if report['repeats']!=1:raise ValueError('Unexpected trial count')
        seen.extend(report['image_ids']);rows.extend(report['raw_rows'])
        telemetry.extend(json.loads(s) for s in (directory/'guard/telemetry.jsonl').read_text().splitlines())
        for mode in predictions:
            data=json.loads((directory/f'workload/{mode}-predictions.coco.json').read_text())
            if {d['image_id'] for d in data}!=set(report['image_ids']):raise ValueError('Missing/foreign detections')
            predictions[mode].extend(data)
    if seen!=expected or len(set(seen))!=len(expected):raise ValueError('Missing/duplicate images')
    if len(rows)!=2*len(expected):raise ValueError('Missing timing rows')
    gt_path=ROOT/manifest['subset_annotations'];assert sha(gt_path)==manifest['subset_annotations_sha256']
    gt=COCO(str(gt_path));metrics={};timing={}
    out=ROOT/'experiments/final-evaluation';out.mkdir(exist_ok=True)
    for mode,data in predictions.items():
        (out/f'{mode}-predictions.coco.json').write_text(json.dumps(data))
        ev=COCOeval(gt,gt.loadRes(data),'bbox');ev.params.imgIds=expected
        ev.evaluate();ev.accumulate();ev.summarize()
        metrics[mode]=dict(ap50_95=float(ev.stats[0]),ap50=float(ev.stats[1]),ap75=float(ev.stats[2]))
        timing[mode]={}
        for scope in ['model_ms','total_ms']:
            values=np.array([r[scope] for r in rows if r['mode']==mode])
            timing[mode][scope]=dict(mean=float(values.mean()),median=float(np.median(values)),p95=float(np.percentile(values,95)))
    # One paired trial per image; cluster resampling is over held-out images.
    delta=np.array([next(r['total_ms'] for r in rows if r['image_id']==i and r['mode']=='dual')
                   -next(r['total_ms'] for r in rows if r['image_id']==i and r['mode']=='original') for i in expected])
    boot=np.random.default_rng(42).choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
    report=dict(status='COMPLETE',images=len(expected),guarded_chunks=(len(expected)+size-1)//size,
        configuration_sha256=sha(config_path),metrics=metrics,timing_ms=timing,
        paired_dual_minus_cpu_ms=float(delta.mean()),image_bootstrap_95ci_ms=list(map(float,np.percentile(boot,[2.5,97.5]))),
        latency_reduction_percent=float(100*(1-timing['dual']['total_ms']['mean']/timing['original']['total_ms']['mean'])),
        maximum_observed_c={k:max(t[k] for t in telemetry) for k in ['cpu_c','npu0_c','npu1_c']},
        dual_stage_mean_ms={key:float(np.mean([r[key] for r in rows if r['mode']=='dual']))
                            for key in ['cpu_pre_ms','first_npu_ms','cpu_bridge_ms','second_npu_ms','cpu_back_ms']},
        any_throttle_or_power_flag=any(t['throttled']&0xf for t in telemetry),
        annotations=manifest['annotations'],raw_rows=rows,
        scope=f'Frozen preprocessed tensor through inference and box decoding. Two warmups/mode/chunk excluded. {size}-image chunks with cool-down; continuous throughput is not measured.',
        energy='Not measured: no whole-board external power measurement. Do not infer energy savings from latency.',
        limitations='Project holdout sampled once from COCO val2017, disjoint from project development/calibration. Not a new domain or necessarily unseen during pretrained-model development. Guard/checkpoint overhead and cooling distinguish this protocol from historical runs.')
    native_path=out/'native-reference/summary.json'
    if native_path.exists():
        native=json.loads(native_path.read_text())
        if native['image_ids']!=expected:raise ValueError('Native reference used different images')
        report['native_pytorch_ap50_95']=native['coco_bbox_ap_50_95']
        report['cpu_onnx_minus_native_ap']=metrics['original']['ap50_95']-native['coco_bbox_ap_50_95']
        report['hybrid_minus_native_ap']=metrics['dual']['ap50_95']-native['coco_bbox_ap_50_95']
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='raw_rows'},indent=2))


if __name__=='__main__':main()
