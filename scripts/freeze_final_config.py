"""Freeze model hashes and protocol before holdout inference; refuses overwrite."""
from datetime import datetime,timezone
import json
from run_rfdetr_hybrid import ROOT,sha


def main():
    out=ROOT/'experiments/final-evaluation/frozen-config.json'
    if out.exists():raise SystemExit('Configuration already frozen')
    paths={'original':'models/rfdetr-nano-onnx/rfdetr-nano.onnx',
        'pre0':'models/rfdetr-noqkvfusion/pre-cut/front.onnx','back0':'models/rfdetr-noqkvfusion/post-cut/back.onnx',
        'pre1':'models/rfdetr-mlp1/pre-cut/front.onnx','back1':'models/rfdetr-mlp1/post-cut/back.onnx',
        'bridge':'models/rfdetr-dual-mlp/bridge.onnx','hef0':'models/rfdetr-mlp0.hef','hef1':'models/rfdetr-mlp1.hef'}
    manifest='datasets/coco2017/holdout200.json';inputs='artifacts/rfdetr-holdout-inputs/evaluation200-nchw.npy'
    config=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
        architecture='RF-DETR Nano; encoder MLP0 and MLP1 on Hailo-8; CPU pre, attention bridge and back',
        scheduler='manual',threads=4,ort_spinning=False,chunk_size=10,guard_cpu_stop_c=65,
        guard_npu_stop_c=65,guard_max_seconds=20,cool_below_c=45,min_rest_seconds=20,
        manifest=manifest,manifest_sha256=sha(ROOT/manifest),inputs=inputs,inputs_sha256=sha(ROOT/inputs),
        runtime_hashes={k:sha(ROOT/v) for k,v in paths.items()},model_hashes={v:sha(ROOT/v) for v in paths.values()},
        runner_sha256=sha(ROOT/'scripts/run_dual_mlp.py'),
        selection='Guarded five-image ABBA gave only0.51ms CPU-adjusted round-robin benefit; insufficient evidence for meaningful gain. Retain simpler manual mode before holdout inference.',
        energy_measurement='Unavailable: user confirms no external power meter. Required power-draw item remains outstanding.')
    out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(config,indent=2)+'\n')
    print('Frozen before holdout inference:',out,flush=True)


if __name__=='__main__':main()
