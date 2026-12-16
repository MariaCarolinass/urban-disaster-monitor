"""Export RF-DETR detection confusion matrices on the six-class validation split."""

import json
import hashlib
import numpy as np
import torch
from PIL import Image
from rfdetr import RFDETRMedium, RFDETRNano
from ultralytics.utils.metrics import ConfusionMatrix

from .checkpoint_validation import sha256
from .paths import ROOT
from .plotting.detection_figures import label_boxes
from .results import CLASSES


def run(device="cpu", batch_size=4):
    validation = ROOT / "dataset/valid"
    paths = sorted((validation / "images").glob("*.jpg"))
    fingerprint = hashlib.sha256()
    for path in paths:
        fingerprint.update(path.name.encode())
        fingerprint.update(sha256(path).encode())
        fingerprint.update(sha256(validation / "labels" / f"{path.stem}.txt").encode())
    dataset_digest = fingerprint.hexdigest()
    models = {}
    for variant, model_class in (("nano", RFDETRNano), ("medium", RFDETRMedium)):
        name = f"rfdetr{variant}"
        output = ROOT / "models" / name
        checkpoint = ROOT / "notebooks/generated/weights" / f"{name}.pth"
        config = json.loads((output / "training_config.json").read_text())
        if config["class_names"] != CLASSES:
            raise ValueError(f"Unexpected class order in {output}")
        model = model_class(
            pretrain_weights=str(checkpoint), device=device, num_classes=config["num_classes"],
            resolution=config["model_config"]["resolution"],
        )
        matrix = ConfusionMatrix(names=dict(enumerate(CLASSES)))
        digest = sha256(checkpoint)
        work = ROOT / "notebooks/generated/rfdetr-confusion"
        work.mkdir(parents=True, exist_ok=True)
        progress = work / f"{name}-{digest}.json"
        record = json.loads(progress.read_text()) if progress.exists() else {}
        start = 0
        if record.get("dataset_sha256") == dataset_digest:
            matrix.matrix = np.array(record["counts"], dtype=float)
            start = record["processed"]
        for offset in range(start, len(paths), batch_size):
            group = paths[offset:offset + batch_size]
            images = []
            for path in group:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            predicted = model.predict(images, threshold=0.25)
            if not isinstance(predicted, list):
                predicted = [predicted]
            for path, image, detections in zip(group, images, predicted, strict=True):
                targets = label_boxes(validation / "labels" / f"{path.stem}.txt", *image.size)
                labels = torch.tensor([label for label, _ in targets], dtype=torch.int64)
                boxes = torch.tensor([bbox for _, bbox in targets], dtype=torch.float32).reshape(-1, 4)
                matrix.process_batch(
                    {"cls": torch.as_tensor(detections.class_id),
                     "conf": torch.as_tensor(detections.confidence),
                     "bboxes": torch.as_tensor(detections.xyxy)},
                    {"cls": labels, "bboxes": boxes}, conf=0.25, iou_thres=0.50,
                )
            saved = {"dataset_sha256": dataset_digest, "processed": offset + len(group),
                     "counts": matrix.matrix.astype(int).tolist()}
            pending = progress.with_suffix(".tmp")
            pending.write_text(json.dumps(saved))
            pending.replace(progress)
            if saved["processed"] % 64 == 0:
                print(f"{name}: {saved['processed']}/{len(paths)}", flush=True)
        matrix.plot(normalize=False, save_dir=output)
        (output / "confusion_matrix.png").replace(output / "confusion_matrix_final.png")
        models[name] = {"checkpoint_sha256": digest, "counts": matrix.matrix.astype(int).tolist()}
        print(f"{name}: {len(paths)} validation images", flush=True)
    (ROOT / "models/comparisons/rfdetr-confusion.json").write_text(json.dumps({
        "split": "valid", "images": len(paths), "dataset_sha256": dataset_digest,
        "confidence": 0.25, "matching_iou": 0.50,
        "axis_order": [*CLASSES, "background"], "rows": "predicted", "columns": "ground_truth",
        "models": models,
    }, indent=2) + "\n")


if __name__ == "__main__":
    run()
