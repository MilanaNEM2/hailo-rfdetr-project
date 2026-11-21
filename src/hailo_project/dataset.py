"""Deterministic COCO manifests; no downloads, training or image transforms."""
import hashlib
import json
import random
from pathlib import Path

from .graph import save_json


def coco_manifest(annotations, image_root, count, seed, split, purpose, output):
    if purpose == "calibration" and split != "train2017":
        raise ValueError("Use train2017 for calibration; reserve val2017 for evaluation.")
    if purpose == "evaluation" and split != "val2017":
        raise ValueError("Use val2017 for evaluation.")
    if count < 1:
        raise ValueError("count must be positive")
    annotations, root = Path(annotations), Path(image_root).resolve()
    coco = json.loads(annotations.read_text(encoding="utf-8"))
    images = sorted(coco["images"], key=lambda x: x["id"])
    if len({x["id"] for x in images}) != len(images):
        raise ValueError("Duplicate image IDs in annotation file")
    if count > len(images):
        raise ValueError(f"Requested {count} images, only {len(images)} available")
    chosen = sorted(random.Random(seed).sample(images, count), key=lambda x: x["id"])
    records = []
    for item in chosen:
        path = (root / item["file_name"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image path escapes image root")
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append({"image_id": item["id"], "file_name": item["file_name"],
                        "width": item["width"], "height": item["height"],
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    result = {"dataset": "COCO 2017", "declared_split": split, "purpose": purpose,
              "split_verification": "User must supply the official matching annotation file and image root",
              "seed": seed, "count": count, "annotations_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
              "images": records}
    save_json(output, result)
    return result
