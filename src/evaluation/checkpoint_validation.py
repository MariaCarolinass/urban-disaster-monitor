"""Reevaluate best checkpoints for per-class and COCO comparison figures.

This CPU job can take several minutes. Use the resulting cache to generate comparison figures.
The resulting JSON is an auditable cache of the exact values plotted.
"""

import hashlib
import json

import numpy as np
from ultralytics import YOLO, __version__ as ultralytics_version

from .paths import ROOT
OUTPUT = ROOT / "models/comparisons/checkpoint-validation.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(device="cpu"):
    protocol = f"Ultralytics val, split=val, imgsz=640, batch=8, device={device}"
    previous = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    models = {}
    data = ROOT / "dataset/data.yaml"
    for family in ("11", "26"):
        for variant in "nsml":
            name = f"yolo{family}{variant}"
            weights = ROOT / f"models/yolov{family}{variant}/weights/best.pt"
            digest = sha256(weights)
            cached = previous.get("models", {}).get(name, {})
            if (cached.get("checkpoint_sha256") == digest
                    and previous.get("protocol") == protocol
                    and previous.get("ultralytics_version") == ultralytics_version
                    and "map50_95" in cached):
                models[name] = cached
                continue
            box = YOLO(str(weights)).val(
                data=str(data), split="val", imgsz=640, batch=8, workers=0,
                plots=False, verbose=False, device=device, project="/tmp/udm-validation-runs",
                name=name, exist_ok=True,
            ).box
            models[name] = {
                "precision": float(box.mp), "recall": float(box.mr),
                "map50": float(box.map50), "map50_95": float(box.map),
                "classes": np.asarray(box.ap_class_index, dtype=int).tolist(),
                "ap50": np.asarray(box.all_ap)[:, 0].tolist(),
                "weights": str(weights.relative_to(ROOT)), "data": str(data.relative_to(ROOT)),
                "checkpoint_sha256": digest,
            }
            print(name, models[name]["map50"], flush=True)
    payload = {"protocol": protocol,
               "ultralytics_version": ultralytics_version, "dataset_images": 383,
               "class_order": ["cat", "civilian", "cow", "dog", "horse", "rescuer"],
               "models": models}
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    run()
