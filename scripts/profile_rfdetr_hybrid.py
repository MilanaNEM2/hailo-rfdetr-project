"""Balanced paired timing of the existing patch split; no model changes.

Alternate CPU/hybrid order, group repeat differences by image, and profile CPU ops.
Times start from frozen preprocessed tensors, never raw JPEGs.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import time

from run_rfdetr_hybrid import ROOT,decode,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',type=int,default=20);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--pre',default=None)
    p.add_argument('--back',default='models/rfdetr-patch-split/back.onnx')
    p.add_argument('--hef',default='models/rfdetr-patch-front.hef')
    p.add_argument('--output-dir',default='artifacts/rfdetr-profile')
    p.add_argument('--disable-spinning',action='store_true')
    args=p.parse_args()
    if not 1<=args.images<=100 or not 1<=args.repeats<=10:p.error('Invalid count')
    import numpy as np
    import onnxruntime as ort
    import hailo_platform as hp
    out=ROOT/args.output_dir;out.mkdir(parents=True,exist_ok=True)
    path=ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy'
    meta=json.loads((path.parent/'metadata.json').read_text());assert sha(path)==meta['sha256']
    data=np.load(path,mmap_mode='r');manifest=json.loads((ROOT/'datasets/coco2017/evaluation100.json').read_text())
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
    if args.disable_spinning:
        opt.add_session_config_entry('session.intra_op.allow_spinning','0')
        opt.add_session_config_entry('session.inter_op.allow_spinning','0')
    full=ort.InferenceSession(str(ROOT/'models/rfdetr-nano-onnx/rfdetr-nano.onnx'),opt,providers=['CPUExecutionProvider'])
    back=ort.InferenceSession(str(ROOT/args.back),opt,providers=['CPUExecutionProvider'])
    pre=ort.InferenceSession(str(ROOT/args.pre),opt,providers=['CPUExecutionProvider']) if args.pre else None
    hef=hp.HEF(str(ROOT/args.hef));iv=hef.get_input_vstream_infos()[0];ov=hef.get_output_vstream_infos()[0]
    telemetry=lambda:{x:subprocess.check_output(['vcgencmd',x],text=True).strip() for x in ['measure_temp','get_throttled']}
    before=telemetry();rows=[]
    with hp.VDevice() as device:
        group=device.configure(hef,hp.ConfigureParams.create_from_hef(hef,interface=hp.HailoStreamInterface.PCIe))[0]
        ip=hp.InputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
        op=hp.OutputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
        for param in op.values():param.user_buffer_format.order=hp.FormatOrder.NHWC
        with hp.InferVStreams(group,ip,op) as pipe,group.activate(group.create_params()):
            def run(mode,tensor,item):
                t0=time.perf_counter();stages={}
                if mode=='cpu':raw=full.run(None,{'input':tensor})
                else:
                    if pre is not None:
                        tokens=pre.run(None,{'input':tensor})[0];prepared=time.perf_counter()
                        if tokens.shape!=(4,145,384) or tuple(iv.shape)!=(4,145,384):raise ValueError('Unverified MLP token input')
                        a=np.ascontiguousarray(tokens.reshape(1,4,145,384))
                        stages['cpu_pre_ms']=(prepared-t0)*1000
                    else:
                        prepared=t0;a=np.ascontiguousarray(tensor.transpose(0,2,3,1))
                    t1=time.perf_counter()
                    features=pipe.infer({iv.name:a})[ov.name];t2=time.perf_counter()
                    if pre is not None:bridge=np.ascontiguousarray(features.reshape(4,145,384))
                    else:bridge=np.ascontiguousarray(features.transpose(0,3,1,2))
                    t3=time.perf_counter()
                    raw=back.run(None,{back.get_inputs()[0].name:bridge});t4=time.perf_counter()
                    stages.update({'input_layout_ms':(t1-prepared)*1000,'hailo_api_ms':(t2-t1)*1000,
                            'boundary_layout_ms':(t3-t2)*1000,'cpu_back_ms':(t4-t3)*1000})
                inferred=time.perf_counter()
                decode(*raw,item['width'],item['height'],item['image_id'],meta['category_map'])
                end=time.perf_counter()
                return {'mode':mode,'model_ms':(inferred-t0)*1000,'decode_ms':(end-inferred)*1000,
                        'total_ms':(end-t0)*1000,**stages}
            for _ in range(2):
                for mode in ['cpu','hybrid']:run(mode,data[:1].copy(),manifest['images'][0])
            for repeat in range(args.repeats):
                for i,item in enumerate(manifest['images'][:args.images]):
                    tensor=data[i:i+1].copy();order=['cpu','hybrid'] if (repeat+i)%2==0 else ['hybrid','cpu']
                    for position,mode in enumerate(order):rows.append({'repeat':repeat,'image_id':item['image_id'],
                        'position':position,**run(mode,tensor,item)})
                print(f'Repeat {repeat+1}/{args.repeats} complete',flush=True)
    grouped=defaultdict(lambda:defaultdict(list))
    for row in rows:grouped[row['image_id']][row['mode']].append(row['total_ms'])
    delta=np.array([np.mean(v['hybrid'])-np.mean(v['cpu']) for v in grouped.values()])
    rng=np.random.default_rng(42);boot=np.mean(rng.choice(delta,size=(10000,len(delta)),replace=True),axis=1)
    summary={mode:{k:float(np.mean([r[k] for r in rows if r['mode']==mode]))
                   for k in rows[next(i for i,r in enumerate(rows) if r['mode']==mode)] if k.endswith('_ms')}
             for mode in ['cpu','hybrid']}
    # Separate diagnostic run; profiling overhead is excluded from paired timing above.
    profiling=ort.SessionOptions();profiling.intra_op_num_threads=4;profiling.inter_op_num_threads=1
    profiling.enable_profiling=True;profiling.profile_file_prefix=str(out/'ort-full')
    session=ort.InferenceSession(str(ROOT/'models/rfdetr-nano-onnx/rfdetr-nano.onnx'),profiling,providers=['CPUExecutionProvider'])
    for i in range(5):session.run(None,{'input':data[i:i+1].copy()})
    events=json.loads(Path(session.end_profiling()).read_text());operators=defaultdict(float);nodes=defaultdict(float)
    for event in events:
        if event.get('cat')=='Node' and event.get('name','').endswith('_kernel_time'):
            operators[event.get('args',{}).get('op_name','unknown')]+=event.get('dur',0)/1000/5
            nodes[event['name']]+=event.get('dur',0)/1000/5
    report={'image_count':args.images,'repeats':args.repeats,'trials_per_mode':args.images*args.repeats,
        'hef':args.hef,'back':args.back,'pre':args.pre,'disable_spinning':args.disable_spinning,
        'order':'Alternating first mode by image and repeat; two warmups per mode',
        'mean_ms':summary,'paired_delta_ms':float(delta.mean()),
        'image_cluster_bootstrap_95ci_ms':list(map(float,np.percentile(boot,[2.5,97.5]))),
        'cpu_operator_wall_ms_per_image':dict(sorted(operators.items(),key=lambda x:-x[1])),
        'top_cpu_nodes_ms_per_image':dict(sorted(nodes.items(),key=lambda x:-x[1])[:20]),
        'telemetry_before':before,'telemetry_after':telemetry(),'raw_rows':rows,
        'limitations':'20-image development timing by default, not full benchmark. Bootstrap clusters repeated trials by image. No power measurement; Hailo API includes host quantization, transfers and dequantization. ORT node profiling is a separate5-image diagnostic, not model wall time.'}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='raw_rows'},indent=2))


if __name__=='__main__':main()
