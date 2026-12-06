"""Evaluate two real Hailo MLPs with a CPU attention bridge, or profile four modes.

Choose explicit activation (NONE) or automatic ROUND_ROBIN scheduling.
Activation/scheduler, host quantization, transfer and layout work are timed.
"""
import argparse
from contextlib import ExitStack
import json
import os
import subprocess
import time
import numpy as np
import onnxruntime as ort
import hailo_platform as hp
from run_rfdetr_hybrid import ROOT,sha,decode


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--limit',type=int,default=100)
    p.add_argument('--output-dir',default='artifacts/rfdetr-dual-mlp-pi')
    p.add_argument('--scheduler',choices=['manual','round-robin'],default='manual')
    p.add_argument('--dual-only',action='store_true',help='Profile only original CPU and two-block hybrid')
    p.add_argument('--repeats',type=int,default=None,help='Optional short profile repeat count (1..4)')
    p.add_argument('--allow-unguarded',action='store_true',help='Explicit historical reproduction without supervisor')
    p.add_argument('--manifest',default='datasets/coco2017/evaluation100.json')
    p.add_argument('--inputs',default='artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--skip-metrics',action='store_true',help='Save detections for one later whole-holdout evaluation')
    args=p.parse_args()
    if os.environ.get('HAILO_GUARDED_RUN')!='1' and not args.allow_unguarded:
        p.error('Use scripts/guarded_run.py or scripts/safe_scheduler_chunk.py. Direct long runs are disabled by default.')
    if not 1<=args.limit<=100:p.error('limit must be 1..100')
    if args.repeats is not None and (not args.profile or not 1<=args.repeats<=4):
        p.error('--repeats requires --profile and must be 1..4')
    out=ROOT/args.output_dir;out.mkdir(parents=True,exist_ok=True)
    paths={'original':'models/rfdetr-nano-onnx/rfdetr-nano.onnx',
           'pre0':'models/rfdetr-noqkvfusion/pre-cut/front.onnx',
           'back0':'models/rfdetr-noqkvfusion/post-cut/back.onnx',
           'pre1':'models/rfdetr-mlp1/pre-cut/front.onnx',
           'back1':'models/rfdetr-mlp1/post-cut/back.onnx',
           'bridge':'models/rfdetr-dual-mlp/bridge.onnx'}
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
    for k in ['session.intra_op.allow_spinning','session.inter_op.allow_spinning']:
        opt.add_session_config_entry(k,'0')
    sessions={k:ort.InferenceSession(str(ROOT/v),opt,providers=['CPUExecutionProvider']) for k,v in paths.items()}
    def cpu(key,x):
        s=sessions[key];return s.run(None,{s.get_inputs()[0].name:x})
    source=ROOT/args.inputs
    metadata=json.loads((source.parent/'metadata.json').read_text());assert sha(source)==metadata['sha256']
    data=np.load(source,mmap_mode='r')
    manifest=json.loads((ROOT/args.manifest).read_text())
    assert metadata['image_ids']==[i['image_id'] for i in manifest['images']]
    if data.shape!=(len(manifest['images']),3,384,384):raise ValueError('Input tensor shape mismatch')
    count=min(20,args.limit) if args.profile else args.limit
    if args.start<0 or args.start+count>len(manifest['images']):p.error('Chunk outside manifest')
    repeats=(args.repeats or 4) if args.profile else 1
    modes=['original','mlp0','mlp1','dual'] if args.profile else ['original','dual']
    if args.dual_only:modes=['original','dual']
    telemetry=lambda:{k:subprocess.check_output(['vcgencmd',k],text=True).strip()
                      for k in ['measure_temp','get_throttled']}
    before=telemetry();rows=[];predictions={m:[] for m in modes}
    hefs=[hp.HEF(str(ROOT/f'models/rfdetr-mlp{i}.hef')) for i in range(2)]
    params=hp.VDevice.create_params()
    params.scheduling_algorithm=(hp.HailoSchedulingAlgorithm.NONE if args.scheduler=='manual'
                                 else hp.HailoSchedulingAlgorithm.ROUND_ROBIN)
    with hp.VDevice(params) as device, ExitStack() as stack:
        endpoints=[]
        for hef in hefs:
            iv=hef.get_input_vstream_infos()[0];ov=hef.get_output_vstream_infos()[0]
            if tuple(iv.shape)!=(4,145,384):raise ValueError('Unexpected MLP input layout')
            group=device.configure(hef,hp.ConfigureParams.create_from_hef(hef,interface=hp.HailoStreamInterface.PCIe))[0]
            if args.scheduler=='round-robin':
                group.set_scheduler_threshold(1)
                group.set_scheduler_timeout(0)
            ip=hp.InputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
            op=hp.OutputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
            for v in op.values():v.user_buffer_format.order=hp.FormatOrder.NHWC
            pipe=stack.enter_context(hp.InferVStreams(group,ip,op))
            endpoints.append((group,pipe,iv.name,ov.name))

        def npu(i,tokens):
            group,pipe,input_name,output_name=endpoints[i]
            x=np.ascontiguousarray(tokens.reshape(1,4,145,384))
            if args.scheduler=='round-robin':
                y=pipe.infer({input_name:x})[output_name]
            else:
                with group.activate(group.create_params()):
                    y=pipe.infer({input_name:x})[output_name]
            return np.ascontiguousarray(y.reshape(4,145,384))

        def run(mode,x):
            stages={}
            if mode=='original':return cpu('original',x),stages
            t=time.perf_counter()
            z=cpu('pre1' if mode=='mlp1' else 'pre0',x)[0]
            t1=time.perf_counter();stages['cpu_pre_ms']=(t1-t)*1000
            z=npu(1 if mode=='mlp1' else 0,z)
            t2=time.perf_counter();stages['first_npu_ms']=(t2-t1)*1000
            if mode=='dual':
                z=cpu('bridge',z)[0];t3=time.perf_counter()
                stages['cpu_bridge_ms']=(t3-t2)*1000
                z=npu(1,z);t4=time.perf_counter()
                stages['second_npu_ms']=(t4-t3)*1000
            else:t4=t2
            result=cpu('back0' if mode=='mlp0' else 'back1',z)
            stages['cpu_back_ms']=(time.perf_counter()-t4)*1000
            return result,stages

        for mode in modes:
            for _ in range(2):run(mode,data[:1].copy())
        for repeat in range(repeats):
            for i,item in enumerate(manifest['images'][args.start:args.start+count]):
                offset=(repeat+i+args.start)%len(modes);x=data[args.start+i:args.start+i+1].copy()
                for position,mode in enumerate(modes[offset:]+modes[:offset]):
                    start=time.perf_counter();raw,stages=run(mode,x);inferred=time.perf_counter()
                    dets=decode(*raw,item['width'],item['height'],item['image_id'],metadata['category_map'])
                    end=time.perf_counter()
                    rows.append(dict(repeat=repeat,index=i,image_id=item['image_id'],position=position,mode=mode,
                        model_ms=(inferred-start)*1000,total_ms=(end-start)*1000,**stages))
                    if not args.profile:predictions[mode].extend(dets)
                if not args.profile:print(f'Image {i+1}/{count}',flush=True)
                # Persist completed images outside timing; an interrupted chunk
                # is never mistaken for a completed accuracy/benchmark report.
                checkpoint=dict(status='PARTIAL',repeat=repeat,completed_index=i,
                                raw_rows=rows,predictions=predictions if not args.profile else None)
                temporary=out/'checkpoint.tmp'
                temporary.write_text(json.dumps(checkpoint))
                temporary.replace(out/'checkpoint.json')
            print('Repeat',repeat+1,flush=True)
    metrics={}
    if not args.profile:
        for mode,items in predictions.items():
            (out/f'{mode}-predictions.coco.json').write_text(json.dumps(items))
        if not args.skip_metrics:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
            gt_path=ROOT/manifest['subset_annotations'];assert sha(gt_path)==manifest['subset_annotations_sha256']
            gt=COCO(str(gt_path))
        for mode,items in predictions.items():
            if args.skip_metrics:continue
            ev=COCOeval(gt,gt.loadRes(items),'bbox');ev.params.imgIds=metadata['image_ids'][:count]
            ev.params.imgIds=metadata['image_ids'][args.start:args.start+count]
            ev.evaluate();ev.accumulate();ev.summarize()
            metrics[mode]=dict(ap50_95=float(ev.stats[0]),ap50=float(ev.stats[1]),ap75=float(ev.stats[2]))
    comparisons={}
    for baseline in modes[:-1]:
        delta=np.array([np.mean([r['total_ms'] for r in rows if r['index']==i and r['mode']=='dual'])
                        -np.mean([r['total_ms'] for r in rows if r['index']==i and r['mode']==baseline]) for i in range(count)])
        boot=np.random.default_rng(42).choice(delta,size=(10000,len(delta)),replace=True).mean(axis=1)
        comparisons[baseline]=dict(dual_minus_baseline_ms=float(delta.mean()),
            image_cluster_bootstrap_95ci_ms=list(map(float,np.percentile(boot,[2.5,97.5]))))
    means={m:{k:float(np.mean([r[k] for r in rows if r['mode']==m]))
              for k in next(r for r in rows if r['mode']==m) if k.endswith('_ms')} for m in modes}
    report=dict(status='COMPLETE',image_count=count,start=args.start,
        image_ids=metadata['image_ids'][args.start:args.start+count],repeats=repeats,mean_ms=means,metrics=metrics,
        manifest_sha256=sha(ROOT/args.manifest),
        comparisons=comparisons,raw_rows=rows,hashes={**{k:sha(ROOT/v) for k,v in paths.items()},
        **{f'hef{i}':sha(ROOT/f'models/rfdetr-mlp{i}.hef') for i in range(2)}},input_sha256=sha(source),
        telemetry_before=before,telemetry_after=telemetry(),hailort=hp.__version__,onnxruntime=ort.__version__,
        scheduling=('NONE; sequential explicit activate/infer/deactivate' if args.scheduler=='manual'
                    else 'ROUND_ROBIN; threshold1 timeout0ms; no explicit activation'),
        scheduler=args.scheduler,
        order='Cyclic by image and repeat; profile has equal counts in each position per image',
        scope='Frozen tensor through model and box decode; no preprocessing, IO, loading or rendering.',
        limitations='Fixed development set. Separate float-trained calibration for each HEF; joint quantization quality must be judged by actual task AP. No power measurement.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='raw_rows'},indent=2),flush=True)


if __name__=='__main__':main()
