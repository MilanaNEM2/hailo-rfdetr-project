"""Fold only the proven image-independent initial CLS-token Tile.

Exact pattern checks prevent replacing a token that depends on image features.
No transformer-layer CLS token after attention is folded.
"""
import json
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unroll-windows',action='store_true')
    args=parser.parse_args()
    source=ROOT/'models/rfdetr-candidates/simplified.onnx'
    model=onnx.load(source)
    by_name={n.name:n for n in model.graph.node}
    find=lambda suffix:next(n for n in model.graph.node if n.name.endswith(suffix))
    arrays={v.name:numpy_helper.to_array(v) for v in model.graph.initializer}
    concat=find('/embeddings/Concat');add=find('/embeddings/Add')
    sliced=find('/embeddings/Slice');tile=find('/embeddings/Tile')
    axis=lambda n:next(a.i for a in n.attribute if a.name=='axis')
    assert concat.op_type=='Concat' and axis(concat)==1
    cls=arrays[concat.input[0]];assert cls.shape==(1,1,384)
    assert add.op_type=='Add' and add.input[0]==concat.output[0]
    positions=arrays[add.input[1]];assert positions.shape==(1,577,384)
    assert sliced.op_type=='Slice' and sliced.input[0]==add.output[0]
    assert [arrays[x].tolist() for x in sliced.input[1:]]==[[0],[1],[1],[1]]
    assert tile.op_type=='Tile' and tile.input[0]==sliced.output[0]
    repeats=arrays[tile.input[1]];assert repeats.tolist()==[4,1,1]
    value=np.tile(cls+positions[:,:1,:],repeats).astype(np.float32)
    model.graph.node.remove(tile)
    model.graph.initializer.append(numpy_helper.from_array(value,tile.output[0]))
    if args.unroll_windows:
        # Keep the CLS insertion on sequence axis, not a repeated batch axis.
        join=find('/embeddings/Concat_1')
        assert axis(join)==1 and join.input[0]==tile.output[0]
        prefix='window_unroll/'
        def constant(name,array):
            key=prefix+name
            model.graph.initializer.append(numpy_helper.from_array(np.asarray(array),key))
            return key
        flatshape=constant('flatshape',np.array([1,576,384],np.int64))
        finalshape=constant('finalshape',np.array([4,145,384],np.int64))
        clsname=constant('cls',value[:1].copy())
        nodes=[onnx.helper.make_node('Reshape',[join.input[1],flatshape],[prefix+'flat'],name=prefix+'flatten_windows')]
        parts=[]
        for i in range(4):
            starts=constant(f'starts{i}',np.array([i*144],np.int64))
            ends=constant(f'ends{i}',np.array([(i+1)*144],np.int64))
            axes=constant(f'axes{i}',np.array([1],np.int64));steps=constant(f'steps{i}',np.array([1],np.int64))
            window=prefix+f'patches{i}'
            nodes.append(onnx.helper.make_node('Slice',[prefix+'flat',starts,ends,axes,steps],[window],name=prefix+f'slice{i}'))
            parts.extend([clsname,window])
        nodes.append(onnx.helper.make_node('Concat',parts,[prefix+'sequence'],axis=1,name=prefix+'concat_sequence'))
        nodes.append(onnx.helper.make_node('Reshape',[prefix+'sequence',finalshape],list(join.output),name=join.name))
        index=list(model.graph.node).index(join);model.graph.node.remove(join)
        for offset,node in enumerate(nodes):model.graph.node.insert(index+offset,node)
    onnx.checker.check_model(model)
    variant='rfdetr-window-unrolled' if args.unroll_windows else 'rfdetr-static-token'
    directory=ROOT/'models'/variant;directory.mkdir(exist_ok=True)
    destination=directory/'simplified.onnx';onnx.save(model,destination)
    opts=ort.SessionOptions();opts.intra_op_num_threads=4
    sessions=[ort.InferenceSession(str(x),opts,providers=['CPUExecutionProvider']) for x in [source,destination]]
    inputs=np.load(ROOT/'artifacts/rfdetr-eval-inputs/evaluation100-nchw.npy',mmap_mode='r')
    checks=[]
    for i in range(100):
        outputs=[s.run(None,{'input':inputs[i:i+1].copy()}) for s in sessions]
        checks.append({'index':i,'max_abs_error':max(float(np.abs(a-b).max()) for a,b in zip(*outputs))})
    report={'rewrite':'Initial CLS+position constant broadcast, replacing Tile only',
        'window_insertion_unrolled':args.unroll_windows,
        'constant_shape':list(value.shape),'pattern_proven_image_independent':True,
        'image_count':100,'max_abs_error':max(x['max_abs_error'] for x in checks),'checks':checks,
        'limitations':'Compared to the simplified graph. Original versus simplified is a separate check; no INT8 claim.'}
    out=ROOT/'artifacts'/variant;out.mkdir(exist_ok=True)
    (out/'fold-validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Constant CLS fold: max difference on100 images',report['max_abs_error'],flush=True)
    if report['max_abs_error']!=0:raise SystemExit(1)


if __name__=='__main__':main()
