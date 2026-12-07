"""Guarded development-only CPU remainder profiling or candidate comparison."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time
import numpy as np
from experimental_dual_pipeline import Pipeline
from run_rfdetr_hybrid import ROOT,sha,decode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['profile','timing','accuracy'],required=True)
    p.add_argument('--limit',type=int,default=3);p.add_argument('--start',type=int,default=0)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--output-dir',required=True)
    args=p.parse_args()
    if os.environ.get('HAILO_GUARDED_RUN')!='1':p.error('Run through guarded_run.py')
    if not 1<=args.limit<=10 or not 1<=args.repeats<=4 or not 0<=args.start<=100-args.limit:p.error('Invalid development chunk')
    if args.phase=='accuracy' and args.repeats!=1:p.error('Accuracy requires one prediction set per image')
    out=ROOT/args.output_dir;out.mkdir(parents=True,exist_ok=True)
    manifest_path=ROOT/'datasets/coco2017/evaluation100.json';manifest=json.loads(manifest_path.read_text())
    source=ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy'
    meta=json.loads((source.parent/'metadata.json').read_text());assert sha(source)==meta['sha256']
    data=np.load(source,mmap_mode='r')
    if meta['image_ids']!=[i['image_id'] for i in manifest['images']] or data.shape!=(100,3,384,384):
        raise ValueError('Development input metadata mismatch')
    paths={'float':'models/rfdetr-mlp1/post-cut/back.onnx'}
    if args.phase!='profile':paths['int8']='models/rfdetr-cpu-int8/back.onnx'
    rows=[];predictions={key:[] for key in paths};profile_path=None
    with Pipeline(paths,out if args.phase=='profile' else None) as pipeline:
        if args.phase!='profile':
            for key in paths:
                for _ in range(2):pipeline.run(key,data[:1].copy())
        for repeat in range(args.repeats):
            for index in range(args.start,args.start+args.limit):
                item=manifest['images'][index];order=list(paths)
                if (index+repeat)%2:order.reverse()
                for position,key in enumerate(order):
                    start=time.perf_counter();raw,back_ms=pipeline.run(key,data[index:index+1].copy());inferred=time.perf_counter()
                    dets=decode(*raw,item['width'],item['height'],item['image_id'],meta['category_map']);end=time.perf_counter()
                    rows.append(dict(index=index,image_id=item['image_id'],repeat=repeat,position=position,mode=key,
                        cpu_back_ms=back_ms,model_ms=(inferred-start)*1000,total_ms=(end-start)*1000))
                    if args.phase=='accuracy':predictions[key].extend(dets)
                (out/'checkpoint.json').write_text(json.dumps(dict(status='PARTIAL',rows=rows,predictions=predictions)))
        if args.phase=='profile':profile_path=Path(pipeline.sessions['float'].end_profiling())
    means={key:{scope:float(np.mean([r[scope] for r in rows if r['mode']==key]))
                for scope in ['cpu_back_ms','model_ms','total_ms']} for key in paths}
    report=dict(status='COMPLETE',phase=args.phase,image_ids=[i['image_id'] for i in manifest['images'][args.start:args.start+args.limit]],
        repeats=args.repeats,mean_ms=means,raw_rows=rows,manifest_sha256=sha(manifest_path),
        model_sha256={k:sha(ROOT/path) for k,path in paths.items()},
        hefs_sha256={str(i):sha(ROOT/f'models/rfdetr-mlp{i}.hef') for i in [0,1]},
        scope='Frozen development tensor through same two Hailo MLPs and CPU parts, then box decoding. No preparation, IO or loading.',
        limitations='Development-only candidate. Profiling overhead is diagnostic and excluded from separate timing runs. This does not replace the frozen200-image final result.')
    if profile_path:
        operators=defaultdict(float);nodes=defaultdict(float);mlp=0;calls=args.limit*args.repeats
        for event in json.loads(profile_path.read_text()):
            if event.get('cat')=='Node' and event.get('name','').endswith('_kernel_time'):
                value=event.get('dur',0)/1000/calls
                operators[event['args'].get('op_name','unknown')]+=value;nodes[event['name']]+=value
                if '/mlp/fc' in event['name']:mlp+=value
        report.update(operator_wall_ms=dict(sorted(operators.items(),key=lambda x:-x[1])),
                      top_nodes_wall_ms=dict(sorted(nodes.items(),key=lambda x:-x[1])[:30]),
                      encoder_mlp_linear_wall_ms=mlp)
    for key,items in predictions.items():
        if items:(out/f'{key}-predictions.coco.json').write_text(json.dumps(items))
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='raw_rows'},indent=2),flush=True)


if __name__=='__main__':main()
