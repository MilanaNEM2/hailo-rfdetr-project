"""CPU reference execution and an explicit name-based two-stage seam."""
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .graph import save_json


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def validate_partition(full_path, front_path, back_path, inputs_npz, output_path,
                       repeats=10, rtol=1e-4, atol=1e-5):
    if repeats < 1 or rtol < 0 or atol < 0:
        raise ValueError("repeats must be positive and tolerances non-negative")
    full, front, back = [session(p) for p in (full_path, front_path, back_path)]
    with np.load(inputs_npz, allow_pickle=False) as archive:
        inputs = {name: archive[name] for name in archive.files}
    if set(inputs) != {x.name for x in full.get_inputs()}:
        raise ValueError("NPZ keys must exactly match full-model input tensor names.")
    if {x.name for x in full.get_outputs()} != {x.name for x in back.get_outputs()}:
        raise ValueError("Full/back output name sets differ.")
    front_output_names = [x.name for x in front.get_outputs()]
    if set(front_output_names) != {x.name for x in back.get_inputs()}:
        raise ValueError("Front output names must exactly match back input names.")

    def run_split():
        start = time.perf_counter()
        tensors = front.run(None, {x.name: inputs[x.name] for x in front.get_inputs()})
        middle = time.perf_counter()
        # No simulated PCIe timing. Both sessions run in host memory on the CPU.
        seam = dict(zip(front_output_names, tensors))
        result = back.run(None, seam)
        end = time.perf_counter()
        return result, seam, [(middle-start)*1000, (end-middle)*1000, (end-start)*1000]

    expected = dict(zip([x.name for x in full.get_outputs()], full.run(None, inputs)))
    run_split()  # warm up both split sessions; full was warmed by reference execution
    split_outputs, seam, _ = run_split()
    checks = []
    for name, actual in zip([x.name for x in back.get_outputs()], split_outputs):
        ref = expected[name]
        same_shape = ref.shape == actual.shape
        finite = bool(np.all(np.isfinite(ref)) and np.all(np.isfinite(actual)))
        close = bool(same_shape and finite and np.allclose(ref, actual, rtol=rtol, atol=atol))
        delta = float(np.max(np.abs(ref.astype(np.float64)-actual.astype(np.float64)))) if same_shape and ref.size and finite else None
        checks.append({"output": name, "reference_shape": list(ref.shape), "split_shape": list(actual.shape),
                       "allclose": close, "max_abs_error": delta})
    split_times, full_times = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        full.run(None, inputs)
        full_times.append((time.perf_counter()-start)*1000)
        split_times.append(run_split()[2])
    report = {"status": "PASS" if all(x["allclose"] for x in checks) else "FAIL",
              "execution": "CPU_ONLY_FLOAT_REFERENCE", "python": platform.python_version(),
              "onnxruntime": ort.__version__, "platform": platform.platform(),
              "rtol": rtol, "atol": atol, "repeats": repeats,
              "outputs": checks,
              "seam": [{"name": k, "shape": list(v.shape), "dtype": str(v.dtype), "bytes": v.nbytes} for k, v in seam.items()],
              "timing_ms": {"full_samples": full_times, "split_front_back_total_samples": split_times,
                            "full_median": float(np.median(full_times)),
                            "split_total_median": float(np.median(np.asarray(split_times)[:, 2]))},
              "limitations": "CPU smoke timing, not Hailo performance; no PCIe, quantisation, detections or mAP measured"}
    save_json(output_path, report)
    return report
