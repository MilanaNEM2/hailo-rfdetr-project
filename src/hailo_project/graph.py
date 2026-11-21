"""ONNX inventory and explicit, complete graph-frontier extraction."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json

import onnx
from onnx import AttributeProto, TensorProto


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def tensor_description(value):
    tensor = value.type.tensor_type
    shape = None
    if tensor.HasField("shape"):
        shape = [dim.dim_value if dim.HasField("dim_value") else dim.dim_param or None
                 for dim in tensor.shape.dim]
    return {"name": value.name, "dtype": TensorProto.DataType.Name(tensor.elem_type), "shape": shape}


def load_graph(path):
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    return model


def audit_model(model_path, output_dir):
    """List all main/nested graph nodes; hints are NOT Hailo support verdicts."""
    model = load_graph(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    initializers = {v.name for v in model.graph.initializer}

    def visit(graph, scope, inherited_constants):
        constants = inherited_constants | {v.name for v in graph.initializer}
        constants |= {name for node in graph.node if node.op_type == "Constant" for name in node.output}
        for index, node in enumerate(graph.node):
            hints = []
            if node.op_type == "MatMul" and all(x not in constants for x in node.input):
                hints.append("both_operands_not_direct_constants; trace_producers")
            if node.op_type in {"GridSample", "Resize", "NonZero", "Loop", "If", "Attention"}:
                hints.append("review_attributes_shapes_and_toolchain_version")
            rows.append({"scope": scope, "index": index, "name": node.name or f"node_{index}",
                         "domain": node.domain or "ai.onnx", "op_type": node.op_type,
                         "inputs": json.dumps(list(node.input)), "outputs": json.dumps(list(node.output)),
                         "review_hint": ";".join(hints), "hailo_support": "NOT_REVIEWED",
                         "evidence": ""})
            for attr in node.attribute:
                if attr.type == AttributeProto.GRAPH:
                    visit(attr.g, f"{scope}/{index}:{attr.name}", constants)
                elif attr.type == AttributeProto.GRAPHS:
                    for subindex, graph_attr in enumerate(attr.graphs):
                        visit(graph_attr, f"{scope}/{index}:{attr.name}/{subindex}", constants)

    visit(model.graph, "main", set())
    with (output_dir / "operators.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scope", "index", "name", "domain", "op_type",
                                                   "inputs", "outputs", "review_hint", "hailo_support", "evidence"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "model_file": Path(model_path).name,
               "model_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
               "sha256_scope": "ONNX protobuf file only; separately archive/hash external weight files",
               "ir_version": model.ir_version,
               "opsets": {v.domain or "ai.onnx": v.version for v in model.opset_import},
               "node_count_including_nested_graphs": len(rows),
               "operator_counts": dict(sorted(Counter(f"{r['domain']}::{r['op_type']}" for r in rows).items())),
               "inputs": [tensor_description(v) for v in model.graph.input if v.name not in initializers],
               "outputs": [tensor_description(v) for v in model.graph.output],
               "local_functions": [{"domain": f.domain, "name": f.name,
                                    "operators": dict(Counter(n.op_type for n in f.node))} for f in model.functions],
               "support_status": "NOT_REVIEWED: inventory and heuristics do not prove Hailo compatibility"}
    save_json(output_dir / "summary.json", summary)
    return summary


def split_model(model_path, boundary_names, output_dir):
    """Extract front/back models using a user-specified complete tensor frontier.

    Deliberately rejects control-flow/functions and incomplete residual boundaries.
    This does not choose a Hailo-compatible split or change numerical precision.
    """
    model = load_graph(model_path)
    if model.functions or any(a.type in {AttributeProto.GRAPH, AttributeProto.GRAPHS}
                              for n in model.graph.node for a in n.attribute):
        raise ValueError("Inline functions/control flow before using this starter splitter.")
    if not boundary_names or len(set(boundary_names)) != len(boundary_names):
        raise ValueError("Provide non-empty, unique boundary tensor names.")
    boundary = set(boundary_names)
    constants = {v.name for v in model.graph.initializer}
    inputs = [v.name for v in model.graph.input if v.name not in constants]
    outputs = [v.name for v in model.graph.output]
    producers = {v: node for node in model.graph.node for v in node.output}
    if not boundary <= set(producers):
        raise ValueError("Boundary tensors must be outputs of nodes in the main graph.")
    if boundary & set(outputs):
        raise ValueError("Choose internal tensors, not final model outputs.")
    missing, reached, seen = set(), set(), set()
    pending = list(outputs)
    while pending:
        tensor = pending.pop()
        if not tensor or tensor in seen or tensor in constants:
            continue
        seen.add(tensor)
        if tensor in boundary:
            reached.add(tensor)
        elif tensor in producers:
            pending.extend(producers[tensor].input)
        else:
            missing.add(tensor)
    if missing:
        raise ValueError(f"Incomplete frontier; back still depends on {sorted(missing)}. Include all skip-path tensors.")
    if reached != boundary:
        raise ValueError(f"Unused/redundant boundary tensors: {sorted(boundary - reached)}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    front, back = output_dir / "front.onnx", output_dir / "back.onnx"
    # extract_model performs shape inference/checking. Complex exports may need prior simplification.
    onnx.utils.extract_model(str(model_path), str(front), inputs, list(boundary_names))
    onnx.utils.extract_model(str(model_path), str(back), list(boundary_names), outputs)
    contract = {"front_inputs": inputs, "back_outputs": outputs,
                "boundary": [tensor_description(v) for v in onnx.load(str(front)).graph.output],
                "status": "FLOAT_GRAPH_EXTRACTION_ONLY; neither part has been compiled for Hailo"}
    save_json(output_dir / "contract.json", contract)
    return contract
