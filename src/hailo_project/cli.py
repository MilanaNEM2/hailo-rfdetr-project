import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="Local ONNX preparation; no Hailo hardware required")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run a deterministic two-stage ONNX CPU example")
    demo.add_argument("--output-dir", default="artifacts/demo")
    audit = sub.add_parser("audit", help="Inventory operators; Hailo support remains NOT_REVIEWED")
    audit.add_argument("model")
    audit.add_argument("--output-dir", default="artifacts/audit")
    split = sub.add_parser("split", help="Extract at a complete main-graph tensor frontier")
    split.add_argument("model")
    split.add_argument("--boundary", nargs="+", required=True)
    split.add_argument("--output-dir", default="artifacts/split")
    validate = sub.add_parser("validate", help="Compare full and split ONNX CPU outputs")
    for name in ("full", "front", "back", "inputs"):
        validate.add_argument(f"--{name}", required=True)
    validate.add_argument("--output", default="artifacts/validation.json")
    validate.add_argument("--repeats", type=int, default=10)
    manifest = sub.add_parser("coco-manifest", help="Select reproducible image IDs from local COCO files")
    manifest.add_argument("--annotations", required=True)
    manifest.add_argument("--image-root", required=True)
    manifest.add_argument("--count", type=int, required=True)
    manifest.add_argument("--seed", type=int, default=42)
    manifest.add_argument("--split", choices=["train2017", "val2017"], required=True)
    manifest.add_argument("--purpose", choices=["calibration", "evaluation"], required=True)
    manifest.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            from .demo import run_demo
            result = run_demo(args.output_dir)
        elif args.command == "audit":
            from .graph import audit_model
            result = audit_model(args.model, args.output_dir)
        elif args.command == "split":
            from .graph import split_model
            result = split_model(args.model, args.boundary, args.output_dir)
        elif args.command == "validate":
            from .runtime import validate_partition
            result = validate_partition(args.full, args.front, args.back, args.inputs, args.output, args.repeats)
        else:
            from .dataset import coco_manifest
            result = coco_manifest(args.annotations, args.image_root, args.count, args.seed,
                                   args.split, args.purpose, args.output)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    if result.get("status") == "FAIL":
        raise SystemExit(1)
