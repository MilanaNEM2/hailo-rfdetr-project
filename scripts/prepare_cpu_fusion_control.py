"""Prepare CPU-only partition variants with onnxsim QKV fusion disabled.

Run in the DFC environment with onnxsim. This is a timing diagnostic, not a
new calibrated HEF: reuse of the MLP HEF does not validate variant accuracy.
"""
from pathlib import Path
import sys
import onnx
import onnxsim

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT / 'src'))
    from hailo_project.graph import split_model
    out = ROOT / 'models/rfdetr-noqkvfusion'
    out.mkdir(exist_ok=True)
    model, ok = onnxsim.simplify(
        onnx.load(ROOT / 'models/rfdetr-nano-onnx/rfdetr-nano.onnx'),
        skipped_optimizers=['fuse_qkv'])
    if not ok:
        raise ValueError('Simplifier validation failed')
    source = out / 'simplified.onnx'
    onnx.save(model, source)
    before = next(n.input[0] for n in model.graph.node
                  if n.name.endswith('/layer.0/norm2/LayerNormalization'))
    after = next(n.output[0] for n in model.graph.node
                 if n.name.endswith('/layer.0/Add_1'))
    split_model(source, [before], out / 'pre-cut')
    split_model(source, [after], out / 'post-cut')


if __name__ == '__main__':
    main()
