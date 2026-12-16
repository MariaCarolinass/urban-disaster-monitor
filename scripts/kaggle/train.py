"""Training job source packaged by prepare.py for Kaggle."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

MODELS = {
    "yolo11n": 640, "yolo11s": 640, "yolo11m": 640, "yolo11l": 640,
    "yolo26n": 640, "yolo26s": 640, "yolo26m": 640, "yolo26l": 640,
    "rfdetr-nano": 384, "rfdetr-medium": 576,
}
CLASSES = ["cat", "civilian", "cow", "dog", "horse", "rescuer"]
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
REQUIREMENTS = (
    "ultralytics==8.4.183", "rfdetr[train]==1.11.2", "pytorch-lightning==2.6.6",
    "PyYAML==6.0.3",
)


def dataset_snapshot(root):
    """Fingerprint image and label bytes, paths, splits, and class configuration."""
    digest = hashlib.sha256()
    files = [root / "data.yaml"]
    counts = {}
    for split in SPLITS:
        images = sorted(
            path for path in (root / split / "images").iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        labels = {path.stem: path for path in (root / split / "labels").glob("*.txt")}
        stems = {path.stem for path in images}
        if not images or len(stems) != len(images) or stems != labels.keys():
            raise ValueError(f"Expected nonempty {split} split with one label file per image in {root}")
        counts[split] = len(images)
        files.extend(images)
        files.extend(sorted(labels.values()))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"sha256": digest.hexdigest(), "images": counts}


def find_dataset(source, input_root=Path("/kaggle/input")):
    owner, slug = source.split("/")
    mounts = (input_root / slug, input_root / "datasets" / owner / slug)
    candidates = {
        yaml_path.parent.resolve()
        for mount in mounts if mount.is_dir()
        for yaml_path in mount.rglob("data.yaml")
        if all((yaml_path.parent / split / "images").is_dir() for split in SPLITS)
    }
    if len(candidates) != 1:
        raise ValueError(f"Expected one YOLO export for {source} under {input_root}, found {sorted(candidates)}")
    return candidates.pop()


def stage_dataset(source, destination):
    import yaml

    config = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
    names = config["names"]
    if isinstance(names, dict):
        names = [names.get(index, names.get(str(index))) for index in range(len(names))]
    if names != CLASSES or config.get("nc", len(names)) != len(CLASSES):
        raise ValueError(f"Expected project classes in order: {CLASSES}. Found: {names}")
    for split in ("train", "valid"):
        for kind in ("images", "labels"):
            shutil.copytree(source / split / kind, destination / split / kind)
    # Both libraries consume this same export. The test split is held outside fit().
    data = {
        "path": str(destination), "train": "train/images", "val": "valid/images",
        "nc": len(CLASSES), "names": CLASSES,
    }
    (destination / "data.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def training_args(config, dataset, output):
    model = config["model"]
    common = {"epochs": config["epochs"], "seed": config["seed"], "warmup_epochs": 0}
    if model.startswith("yolo"):
        return {
            **common, "data": str(dataset / "data.yaml"), "project": str(output.parent),
            "name": output.name, "imgsz": MODELS[model], "batch": config["batch"],
            "nbs": 16, "workers": 2, "device": 0, "amp": True, "patience": 0,
            "optimizer": "auto", "val": True, "save_period": 5,
        }
    return {
        **common, "dataset_dir": str(dataset), "output_dir": str(output),
        "resolution": MODELS[model], "batch_size": config["batch"],
        "grad_accum_steps": 16 // config["batch"], "num_workers": 2, "device": "cuda:0",
        "amp_dtype": "fp16", "lr": 1e-4, "early_stopping": False, "run_test": False,
        "best_model_metric": "map", "eval_interval": 1, "log_per_class_metrics": True,
        "checkpoint_interval": 5, "tensorboard": False,
    }


def train(config, parameters, output):
    name = config["model"]
    if name.startswith("yolo"):
        from ultralytics import YOLO

        YOLO(f"{name}.pt").train(**parameters)
        return output / "weights" / "best.pt", output / "results.csv"

    from rfdetr import RFDETRMedium, RFDETRNano

    model_class = {"rfdetr-nano": RFDETRNano, "rfdetr-medium": RFDETRMedium}[name]
    model_class().train(**parameters)
    return output / "checkpoint_best_total.pth", output / "metrics.csv"


def runtime_info():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU before starting this training job.")
    gpu = torch.cuda.get_device_properties(0)
    if "T4" not in gpu.name:
        raise RuntimeError(f"Expected NVIDIA T4, got {gpu.name}. Select the T4 accelerator in Kaggle.")
    return {
        "gpu": gpu.name, "vram_bytes": gpu.total_memory, "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("torch", "torchvision", "ultralytics", "rfdetr", "pytorch-lightning")
        },
    }


def run(config):
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    working = Path("/kaggle/working")
    output = working / config["run_name"]
    record_path = working / "run.json"
    record = {**config, "status": "running"}
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    try:
        source = find_dataset(config["dataset"])
        snapshot = dataset_snapshot(source)
        if snapshot != config["snapshot"]:
            raise ValueError(
                f"Dataset mismatch for {config['dataset']}. "
                f"Expected {config['snapshot']}, mounted {snapshot}."
            )
        subprocess.run([sys.executable, "-m", "pip", "install", *REQUIREMENTS], check=True)
        record["runtime"] = runtime_info()
        with tempfile.TemporaryDirectory(prefix="udm-") as tmp:
            previous_directory = Path.cwd()
            os.chdir(tmp)
            try:
                dataset = Path(tmp) / "dataset"
                stage_dataset(source, dataset)
                parameters = training_args(config, dataset, output)
                record["parameters"] = parameters
                record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
                start = time.monotonic()
                weights, metrics = train(config, parameters, output)
                record["training_seconds"] = round(time.monotonic() - start, 2)
            finally:
                os.chdir(previous_directory)
        if not weights.is_file() or not metrics.is_file():
            raise RuntimeError(f"Missing training output: expected {weights} and {metrics}")
        record.update(
            status="completed",
            checkpoint=str(weights.relative_to(working)),
            checkpoint_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
            metrics=str(metrics.relative_to(working)),
        )
    except Exception as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
