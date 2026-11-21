"""Small deterministic ONNX graph, not an RF-DETR/Hailo emulation."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .graph import audit_model, split_model
from .runtime import validate_partition


def make_demo(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    weights = [numpy_helper.from_array(rng.normal(size=shape).astype(np.float32), name)
               for name, shape in [("w1", (4, 8)), ("b1", (8,)), ("w2", (8, 2)), ("b2", (2,))]]
    nodes = [helper.make_node("MatMul", ["image_features", "w1"], ["linear1"], name="project"),
             helper.make_node("Add", ["linear1", "b1"], ["biased"], name="bias1"),
             helper.make_node("Relu", ["biased"], ["features"], name="activation"),
             helper.make_node("MatMul", ["features", "w2"], ["linear2"], name="head"),
             helper.make_node("Add", ["linear2", "b2"], ["scores"], name="bias2")]
    graph = helper.make_graph(nodes, "partition_demo",
                              [helper.make_tensor_value_info("image_features", TensorProto.FLOAT, [1, 4])],
                              [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, 2])], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(directory / "full.onnx"))
    np.savez(directory / "inputs.npz", image_features=rng.normal(size=(1, 4)).astype(np.float32))
    return directory / "full.onnx"


def run_demo(directory):
    directory = Path(directory)
    model = make_demo(directory)
    audit_model(model, directory / "audit")
    split_model(model, ["features"], directory / "split")
    return validate_partition(model, directory / "split/front.onnx", directory / "split/back.onnx",
                              directory / "inputs.npz", directory / "validation.json")
