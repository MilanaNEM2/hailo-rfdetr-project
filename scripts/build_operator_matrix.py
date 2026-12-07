"""Build an evidence-qualified operator inventory, not a universal SDK support list."""
from collections import Counter
import csv
import hashlib
import json
import onnx
from run_rfdetr_hybrid import ROOT,sha


def main():
    source=ROOT/'models/rfdetr-nano-onnx/rfdetr-nano.onnx';model=onnx.load(source)
    counts=Counter(n.op_type for n in model.graph.node)
    evidence={
        'full_parse':'experiments/rfdetr-dfc/parse-full.json',
        'full_trace':'experiments/rfdetr-dfc/parse-full-traceback.txt',
        'initial_prefix':'experiments/rfdetr-partition-search/rfdetr-cut-scan/parse.json',
        'rewritten_prefix':'experiments/rfdetr-partition-search/rfdetr-window-unrolled/parse.json',
        'embedding_build':'experiments/rfdetr-partition-search/dfc-build-embeddings/report.json',
        'patch_build':'experiments/rfdetr-dfc/build-front.json',
        'patch_hardware':'experiments/rfdetr-hybrid-pi/summary.json',
        'mlp0_build':'experiments/rfdetr-partition-search/dfc-build-mlp0/report.json',
        'mlp1_build':'experiments/rfdetr-mlp1/build.json',
        'joint_hardware':'experiments/final-evaluation/summary.json',
        'configuration':'experiments/final-evaluation/frozen-config.json'}
    for path in evidence.values():
        if not (ROOT/path).exists():raise ValueError(f'Missing evidence {path}')
    config=json.loads((ROOT/evidence['configuration']).read_text())
    for layer in [0,1]:
        build=json.loads((ROOT/evidence[f'mlp{layer}_build']).read_text())
        if build['hef_sha256']!=config['runtime_hashes'][f'hef{layer}']:raise ValueError('Build/hardware HEF mismatch')
    compiled={'LayerNormalization','MatMul','Add','Div','Erf','Mul'}
    rows=[]
    for op,count in sorted(counts.items()):
        status='NOT_ISOLATED';context='Remains on CPU in this partition; no isolated NPU support verdict.';refs=[]
        if op in compiled:
            status='COMPILED_AND_EXECUTED_IN_MLP_SUBGRAPH'
            context='Selected instances in layer0/layer1 MLP; compiler may lower/fuse them. Does not prove every shape or dynamic form is supported.'
            refs=['mlp0_build','mlp1_build','joint_hardware','configuration']
            if op=='MatMul':context+=' Only fixed-weight fc1/fc2 instances are validated; activation-by-activation attention MatMul is not isolated.'
        elif op=='Conv':
            status='COMPILED_AND_EXECUTED_IN_PATCH_SUBGRAPH'
            context='Patch projection Conv is lowered to SpaceToDepth plus1x1 Conv. This does not validate all nine full-model Conv nodes.'
            refs=['patch_build','patch_hardware']
        elif op in {'Concat','Tile'}:
            status='LAYOUT_DEPENDENT_PARSER_FAILURE_AND_REWRITE'
            context='Initial CLS Tile lowered to batch Concat fails (UnsupportedConcatLayerError). Exact constant/window rewrites let the norm1 prefix parse; that prefix is not compiled.'
            refs=['initial_prefix','rewritten_prefix']
        elif op=='Split':
            status='VARIANT_SPECIFIC_PARSER_FAILURE'
            context='The onnxsim QKV-fused variant fails on feature Split axis-1. The original model has one Split, which was not separately tested; do not generalize this failure to every Split.'
            refs=['rewritten_prefix']
        elif op=='Softmax':
            status='SPECIFIC_ATTENTION_PARSER_FAILURE'
            context='Rewritten first/third-block prefixes report UnsupportedSoftmaxLayerError in encoder attention. This is a graph/layout-specific result, not a universal Softmax ban.'
            refs=['rewritten_prefix']
        elif op=='Reshape':
            status='PARSER_AND_ALLOCATOR_LAYOUT_FAILURES'
            context='QKV prefix cannot classify attention Reshape; embeddings parse and quantize but allocator cannot add a needed Conv reshape. No claim that all Reshape nodes are unsupported.'
            refs=['rewritten_prefix','embedding_build']
        elif op=='Transpose':
            status='FULL_GRAPH_INTERNAL_PARSER_EXCEPTION'
            context='Full graph raises IndexError in transpose output-format handling. This is not a clean unsupported-operator diagnosis.'
            refs=['full_parse','full_trace']
        elif op=='GridSample':
            context='Deformable-attention sampling stays on CPU; earlier parser failures prevented a direct isolated verdict in these experiments.'
        elif op=='TopK':
            context='CPU path; ranking discontinuity diagnosed across float runtimes. No isolated DFC compilation verdict for TopK.'
        rows.append(dict(operator=op,original_node_count=count,status=status,context=context,evidence_keys=refs))
    out=ROOT/'experiments/operator-support';out.mkdir(exist_ok=True)
    report=dict(source_sha256=sha(source),original_nodes=len(model.graph.node),operator_types=len(counts),
        dfc_version='3.34.0',target='hailo8',runtime='4.23.0',rows=rows,
        evidence={k:dict(path=v,canonical_sha256=hashlib.sha256(
            (json.dumps(json.loads((ROOT/v).read_text()),sort_keys=True,separators=(',',':'))
             if v.endswith('.json') else (ROOT/v).read_text()).encode()).hexdigest(),
            hash_scope='Sorted compact JSON or newline-normalized UTF8 text; independent of checkout line endings')
            for k,v in evidence.items()},
        limitations='Observed results only, scoped to the exact graph variants/layouts and toolchain. Parsed is not compiled; compiled is not hardware-validated. NOT_ISOLATED is not unsupported.')
    (out/'matrix.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'matrix.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    text='# RF-DETR operator evidence matrix\n\n'
    text+='DFC3.34.0 / Hailo-8 / HailoRT4.23.0. Original ONNX:1422 nodes. Status is scoped to the tested instance and graph variant. A CPU-resident operator is not automatically unsupported.\n\n'
    text+='| Operator | Original nodes | Evidence status | Context |\n|---|---:|---|---|\n'
    for row in rows:text+=f"| {row['operator']} | {row['original_node_count']} | {row['status']} | {row['context']} |\n"
    text+='\n## Evidence\n\n'
    for key,path in evidence.items():text+=f'- `{key}`: [{path}](../{path}).\n'
    text+='\n## Why this partition\n\nThe full parser fails internally before giving a complete support assessment. Prefix rewrites remove a proven CLS-layout blocker, but larger attention prefixes still fail on Split/Softmax; an embeddings-only build fails in allocation. In contrast, the two tokenwise MLP residual subgraphs compile and execute with verified HEF hashes. Their pre/attention bridge/back remain on CPU; float recomposition is exact and joint task accuracy is measured on200 held-out images. These are engineering reasons for the chosen cut, not proof that no better partition can exist.\n'
    text+='\nLayerNorm and GELU are included in compiled MLP subgraphs after SDK lowering. GridSample and TopK have no isolated DFC verdict here. A complete prediction-versus-reality audit would require additional minimal isolated operator probes; this matrix reports only the existing evidence.\n'
    (ROOT/'docs/operator-support.md').write_text(text)
    print('Wrote',len(rows),'operator rows with checked evidence hashes')


if __name__=='__main__':main()
