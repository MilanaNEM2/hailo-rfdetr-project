"""Compare full CPU RF-DETR with real Hailo patch-front + CPU remainder on Pi.

Consumes fixed, hashed, already preprocessed evaluation tensors from the laptop.
Reported timings deliberately exclude image decoding, resizing and normalization.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def decode(boxes, logits, width, height, image_id, category_map):
    """Pinned detection contract: sigmoid, stable top300 query/class pairs, cxcywh."""
    if boxes.shape != (1,300,4) or logits.shape != (1,300,91):
        raise ValueError('Unexpected RF-DETR Nano output shape')
    if not np.isfinite(boxes).all() or not np.isfinite(logits).all():
        raise ValueError('Non-finite model outputs')
    probabilities = (1/(1+np.exp(-logits[0]))).reshape(-1)
    indices = np.argsort(-probabilities,kind='stable')[:300]
    result = []
    for flat in indices:
        score = float(probabilities[flat])
        label = int(flat%91)
        if score <= .001 or str(label) not in category_map:
            continue
        cx,cy,w,h = boxes[0,int(flat//91)].astype(np.float64)
        x1,x2 = np.clip([(cx-w/2)*width,(cx+w/2)*width],0,width)
        y1,y2 = np.clip([(cy-h/2)*height,(cy+h/2)*height],0,height)
        result.append({'image_id':image_id,'category_id':category_map[str(label)],
                       'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':score})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit',type=int,default=100)
    p.add_argument('--output-dir',default='artifacts/rfdetr-hybrid-pi')
    p.add_argument('--hef',default='models/rfdetr-patch-front.hef')
    p.add_argument('--back',default='models/rfdetr-patch-split/back.onnx')
    p.add_argument('--pre',default=None,help='Optional CPU pre-part for an internal NPU segment')
    p.add_argument('--alternate-order',action='store_true',help='Alternate CPU/hybrid first per image')
    p.add_argument('--disable-spinning',action='store_true',help='Let inactive ORT worker pools sleep')
    args = p.parse_args()
    if not 1<=args.limit<=100:
        p.error('limit must be 1..100')
    import hailo_platform as hp
    import onnxruntime as ort
    from PIL import Image,ImageDraw,ImageOps
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    out = ROOT/args.output_dir
    (out/'annotated').mkdir(parents=True,exist_ok=True)
    inputs_path = ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy'
    metadata = json.loads((inputs_path.parent/'metadata.json').read_text())
    assert sha(inputs_path)==metadata['sha256']
    inputs = np.load(inputs_path,mmap_mode='r')
    manifest = json.loads((ROOT/'datasets/coco2017/evaluation100.json').read_text())
    assert metadata['image_ids']==[x['image_id'] for x in manifest['images']]
    gt_path = ROOT/manifest['subset_annotations']
    assert sha(gt_path)==manifest['subset_annotations_sha256']
    gt = COCO(str(gt_path))
    options = ort.SessionOptions()
    options.intra_op_num_threads=4
    options.inter_op_num_threads=1
    if args.disable_spinning:
        options.add_session_config_entry('session.intra_op.allow_spinning','0')
        options.add_session_config_entry('session.inter_op.allow_spinning','0')
    full_path=ROOT/'models/rfdetr-nano-onnx/rfdetr-nano.onnx'
    back_path=ROOT/args.back
    hef_path=ROOT/args.hef
    full=ort.InferenceSession(str(full_path),options,providers=['CPUExecutionProvider'])
    back=ort.InferenceSession(str(back_path),options,providers=['CPUExecutionProvider'])
    pre=ort.InferenceSession(str(ROOT/args.pre),options,providers=['CPUExecutionProvider']) if args.pre else None
    assert [o.name for o in full.get_outputs()]==['dets','labels']
    assert [o.name for o in back.get_outputs()]==['dets','labels']
    hef=hp.HEF(str(hef_path))
    if len(hef.get_input_vstream_infos())!=1 or len(hef.get_output_vstream_infos())!=1 or len(back.get_inputs())!=1:
        raise ValueError('This runner requires a single complete frontier; multi-output cuts need an explicit verified name map')
    iv,ov=hef.get_input_vstream_infos()[0],hef.get_output_vstream_infos()[0]
    predictions={'cpu':[],'hybrid':[]}
    rows=[]
    telemetry=lambda:{x:subprocess.check_output(['vcgencmd',x],text=True).strip()
                      for x in ['measure_temp','get_throttled']}
    before=telemetry()
    with hp.VDevice() as device:
        group=device.configure(hef,hp.ConfigureParams.create_from_hef(hef,interface=hp.HailoStreamInterface.PCIe))[0]
        ip=hp.InputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
        op=hp.OutputVStreamParams.make(group,quantized=False,format_type=hp.FormatType.FLOAT32)
        for param in op.values():
            param.user_buffer_format.order=hp.FormatOrder.NHWC
        with hp.InferVStreams(group,ip,op) as pipe,group.activate(group.create_params()):
            boundary_captured=[]
            def hybrid(tensor):
                if pre is None:
                    npu_input=np.ascontiguousarray(tensor.transpose(0,2,3,1))
                else:
                    tokens=pre.run(None,{'input':tensor})[0]
                    if tokens.shape!=(4,145,384) or tuple(iv.shape)!=(4,145,384):
                        raise ValueError('Internal-segment token layout is not the verified MLP0 contract')
                    npu_input=np.ascontiguousarray(tokens.reshape(1,4,145,384))
                features=pipe.infer({iv.name:npu_input})[ov.name]
                if not boundary_captured:
                    np.savez_compressed(out/'boundary-first.npz',features=features)
                    boundary_captured.append(True)
                shape=back.get_inputs()[0].shape
                if shape==[1,384,24,24]:
                    bridge=np.ascontiguousarray(features.transpose(0,3,1,2))
                elif shape in ([1,577,384],[4,145,384]):
                    # Parsed token outputs are NHWC with token/spatial axes, channels last.
                    bridge=np.ascontiguousarray(features).reshape(shape)
                else:
                    raise ValueError(f'Unverified output layout for this candidate: {shape}')
                return back.run(None,{back.get_inputs()[0].name:bridge})
            for _ in range(2):
                full.run(None,{'input':inputs[:1].copy()});hybrid(inputs[:1].copy())
            for i,item in enumerate(manifest['images'][:args.limit]):
                tensor=inputs[i:i+1].copy()
                row={'image_id':item['image_id']}
                order=['hybrid','cpu'] if args.alternate_order and i%2 else ['cpu','hybrid']
                for mode in order:
                    start=time.perf_counter()
                    raw=full.run(None,{'input':tensor}) if mode=='cpu' else hybrid(tensor)
                    inferred=time.perf_counter()
                    dets=decode(*raw,item['width'],item['height'],item['image_id'],metadata['category_map'])
                    ended=time.perf_counter()
                    row[f'{mode}_model_ms']=(inferred-start)*1000
                    row[f'{mode}_with_decode_ms']=(ended-start)*1000
                    predictions[mode].extend(dets)
                    if mode=='hybrid':hybrid_dets=dets
                with Image.open(ROOT/item['relative_path']) as image:
                    drawing=image.convert('RGB')
                draw=ImageDraw.Draw(drawing)
                for d in hybrid_dets:
                    if d['score']>=.4:
                        x,y,w,h=d['bbox'];draw.rectangle((x,y,x+w,y+h),outline='red',width=2)
                        draw.text((x,max(0,y-12)),f"{gt.cats[d['category_id']]['name']} {d['score']:.2f}",fill='red')
                drawing.save(out/'annotated'/item['file_name'])
                rows.append(row)
                print(f"{i+1}/{args.limit} COCO {item['image_id']}: CPU {row['cpu_with_decode_ms']:.1f} ms; hybrid {row['hybrid_with_decode_ms']:.1f} ms",flush=True)
    metrics={}
    for mode,data in predictions.items():
        (out/f'{mode}-predictions.coco.json').write_text(json.dumps(data))
        ev=COCOeval(gt,gt.loadRes(data),'bbox');ev.params.imgIds=metadata['image_ids'][:args.limit]
        ev.evaluate();ev.accumulate();ev.summarize()
        metrics[mode]={'ap50_95':float(ev.stats[0]),'ap50':float(ev.stats[1]),'ap75':float(ev.stats[2])}
    with (out/'per-image.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    timing={k:{'mean':float(np.mean([r[k] for r in rows])),
               'median':float(np.median([r[k] for r in rows])),
               'p95':float(np.percentile([r[k] for r in rows],95))}
            for k in rows[0] if k!='image_id'}
    report={'status':'COMPLETE','created_utc':datetime.now(timezone.utc).isoformat(),'image_count':args.limit,
        'metrics':metrics,'timing_ms':timing,'hef_sha256':sha(hef_path),'full_onnx_sha256':sha(full_path),
        'back_onnx_sha256':sha(back_path),'evaluation_tensors_sha256':metadata['sha256'],
        'hailort':hp.__version__,'onnxruntime':ort.__version__,'threads':4,'batch_size':1,'warmup_excluded':2,
        'hef_file':args.hef,'back_file':args.back,'back_input_shape':back.get_inputs()[0].shape,
        'disable_spinning':args.disable_spinning,
        'pre_file':args.pre,'pre_sha256':sha(ROOT/args.pre) if args.pre else None,
        'order':'Alternating first mode by image' if args.alternate_order else 'CPU first on every image',
        'boundary':'HEF dequantized NHWC -> explicitly validated image/token layout -> ONNX CPU back',
        'telemetry_before':before,'telemetry_after':telemetry(),
        'timing_scope':'Already preprocessed tensor through model and NumPy box decoding. Excludes JPEG decoding, resize/normalization, disk IO, rendering/loading. Hybrid includes host quantization, HailoRT/PCIe, boundary transpose and CPU back.',
        'limitations':'Only the selected segment runs on NPU, not full RF-DETR. Small development set; no power measurement. Single exploratory sweep; order recorded separately.'}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    sheet=Image.new('RGB',(1200,900),'white')
    for i,item in enumerate(manifest['images'][:min(20,args.limit)]):
        with Image.open(out/'annotated'/item['file_name']) as im:
            x,y=i%5*240,i//5*225;sheet.paste(ImageOps.contain(im,(235,190)),(x,y))
            ImageDraw.Draw(sheet).text((x,y+195),f"COCO {item['image_id']} RF-DETR hybrid",fill='black')
    sheet.save(out/'predictions-preview.jpg')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
