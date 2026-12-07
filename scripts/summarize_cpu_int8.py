"""Summarize paired CPU-back INT8 development accuracy and timing without touching holdout."""
import json
import hashlib
import subprocess
from pathlib import Path
import shutil
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from run_rfdetr_hybrid import ROOT,sha


def main():
    manifest_path=ROOT/'datasets/coco2017/evaluation100.json';manifest=json.loads(manifest_path.read_text())
    git_manifest=subprocess.check_output(['git','show','HEAD:datasets/coco2017/evaluation100.json'],cwd=ROOT)
    if json.loads(git_manifest)!=manifest:raise ValueError('Local development manifest differs semantically from Git')
    accepted_manifest_hashes={sha(manifest_path),hashlib.sha256(git_manifest).hexdigest()}
    expected=[i['image_id'] for i in manifest['images']];seen=[];rows=[];samples=[]
    predictions={k:[] for k in ['float','int8']};reference=None
    out=ROOT/'experiments/cpu-mlp-int8';out.mkdir(exist_ok=True)
    for start in range(0,100,10):
        directory=ROOT/f'artifacts/cpu-int8-accuracy/chunk{start:03d}'
        r=json.loads((directory/'workload/summary.json').read_text());g=json.loads((directory/'guard/guard-summary.json').read_text())
        if r['status']!='COMPLETE' or g['status']!='COMPLETE':raise ValueError('Stopped/incomplete chunk')
        if r['image_ids']!=expected[start:start+10] or r['repeats']!=1 or r['manifest_sha256'] not in accepted_manifest_hashes:
            raise ValueError('Mismatched development coverage')
        fingerprint=(r['model_sha256'],r['hefs_sha256'])
        if reference is None:reference=fingerprint
        if fingerprint!=reference:raise ValueError('Model changed during trial')
        seen.extend(r['image_ids']);rows.extend(r['raw_rows'])
        samples.extend(json.loads(line) for line in (directory/'guard/telemetry.jsonl').read_text().splitlines())
        dest=out/directory.name;dest.mkdir(exist_ok=True)
        for src,name in [(directory/'workload/summary.json','workload-summary.json'),
                         (directory/'guard/guard-summary.json','guard-summary.json'),
                         (directory/'guard/telemetry.jsonl','telemetry.jsonl')]:shutil.copy2(src,dest/name)
        for key in predictions:predictions[key].extend(json.loads((directory/f'workload/{key}-predictions.coco.json').read_text()))
    if seen!=expected or len(rows)!=200:raise ValueError('Missing trials')
    gt_path=ROOT/manifest['subset_annotations'];assert sha(gt_path)==manifest['subset_annotations_sha256']
    gt=COCO(str(gt_path));metrics={};timing={}
    for key,items in predictions.items():
        (out/f'{key}-predictions.coco.json').write_text(json.dumps(items))
        ev=COCOeval(gt,gt.loadRes(items),'bbox');ev.params.imgIds=expected
        ev.evaluate();ev.accumulate();ev.summarize()
        metrics[key]=dict(ap50_95=float(ev.stats[0]),ap50=float(ev.stats[1]),ap75=float(ev.stats[2]))
        timing[key]={scope:dict(mean=float(np.mean([r[scope] for r in rows if r['mode']==key])),
            median=float(np.median([r[scope] for r in rows if r['mode']==key])),
            p95=float(np.percentile([r[scope] for r in rows if r['mode']==key],95)))
            for scope in ['cpu_back_ms','model_ms','total_ms']}
    delta=np.array([next(r['total_ms'] for r in rows if r['image_id']==i and r['mode']=='int8')
                   -next(r['total_ms'] for r in rows if r['image_id']==i and r['mode']=='float') for i in expected])
    boot=np.random.default_rng(42).choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
    report=dict(status='COMPLETE_DEVELOPMENT_EXPERIMENT',images=100,metrics=metrics,timing_ms=timing,
        latency_reduction_percent=100*(1-timing['int8']['total_ms']['mean']/timing['float']['total_ms']['mean']),
        ap_delta_percentage_points=100*(metrics['int8']['ap50_95']-metrics['float']['ap50_95']),
        paired_int8_minus_float_ms=float(delta.mean()),image_bootstrap_95ci_ms=list(map(float,np.percentile(boot,[2.5,97.5]))),
        maximum_observed_c={k:max(s[k] for s in samples) for k in ['cpu_c','npu0_c','npu1_c']},
        model_sha256=reference[0],hefs_sha256=reference[1],raw_rows=rows,
        manifest_sha256_runtime=r['manifest_sha256'],manifest_semantics_equal_to_git=True,
        scope='Same two Hailo HEFs; only20 CPU MLP fc1/fc2 MatMul weights/activations are dynamically quantized. No preparation, loading, IO or cooling time in latency.',
        limitations='Development100 used to explore a candidate, not an unseen final validation. Frozen final200 result/config remains unchanged. This speedup is CPU precision optimization, not extra NPU offload; power unmeasured.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='raw_rows'},indent=2))


if __name__=='__main__':main()
