"""Build a private CPU or GPU inference job from the recorded training runs."""

import argparse
import base64
import io
import json
from pathlib import Path
from urllib.parse import urlparse
from zipfile import ZIP_DEFLATED, ZipFile

from evaluate import digest
from train import dataset_snapshot

ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads((ROOT / path).read_text())


def prepare(owner, output, device="cpu", suite="latency"):
    use_gpu = device == "gpu"
    quality_only = suite == "quality"
    if quality_only and not use_gpu:
        raise ValueError("The separate quality suite requires --device gpu")
    base = "models/comparisons"
    runs = load(f"{base}/kaggle-training-runs.json")
    sources = {}
    weights = {}
    for name, run in runs.items():
        if name.startswith("yolov11"):
            continue
        if quality_only and name not in {"rfdetrmedium", "yolov26m"}:
            continue
        is_yolo = name.startswith("yolo")
        folder = f"models/{name}/weights/best.pt" if is_yolo else f"notebooks/generated/weights/{name}.pth"
        weights[name] = {"path": folder, "sha256": run["checkpoint_sha256"],
                         "resolution": run["parameters"]["imgsz" if is_yolo else "resolution"]}
        sources[name] = "/".join(urlparse(run["kaggle_url"]).path.strip("/").split("/")[1:3])
    reference = runs["yolov26m"]
    if not all(run["snapshot"] == reference["snapshot"] for run in runs.values()):
        raise ValueError("Training runs used different dataset snapshots")

    external = load(f"{base}/external-inference.json")
    cpu_benchmark = load(f"{base}/model-inference-times.json")
    public = "https://raw.githubusercontent.com/MariaCarolinass/urban-disaster-monitor/main"
    job = "quality" if quality_only else "inference"
    slug = f"{owner}/udm-{job}-on-{device}"
    config = {
        "dataset": reference["dataset"], "snapshot": reference["snapshot"],
        "weights": weights, "kaggle_url": f"https://www.kaggle.com/code/{slug}",
        "device": "cuda:0" if use_gpu else "cpu",
        "suite": suite,
        "classes": load("models/rfdetrmedium/training_config.json")["class_names"],
        "latency_images": cpu_benchmark["image_files"],
        "video_metadata": external["video"]["metadata"],
        "downloads": [
            {"url": f"{public}/{external[key]['path']}", "path": external[key]["path"], "sha256": external[key]["sha256"]}
            for key in ("image", "video")
        ],
    }
    if quality_only:
        coco = load(f"{base}/coco-vs-custom-yolo26m-common-test.json")
        mosaic = load(f"{base}/qualitative-mosaic.json")
        if (any(report["device"] != "cpu" for report in (coco, mosaic))
                or coco["models"]["custom"]["checkpoint_sha256"] != weights["yolov26m"]["sha256"]
                or mosaic["model_sha256"] != weights["rfdetrmedium"]["sha256"]
                or dataset_snapshot(ROOT / "dataset") != reference["snapshot"]):
            raise ValueError("The GPU quality job requires the recorded CPU evaluation and training snapshot")
        test_images = coco["dataset"]["images"]
        hashes = {"dataset/data.yaml": digest(ROOT / "dataset/data.yaml")}
        for row in test_images:
            image = Path(row["image"])
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            hashes[str(image)] = row["image_sha256"]
            hashes[str(label)] = row["source_label_sha256"]
        for row in mosaic["selected"]:
            image = Path(row["path"])
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            hashes[str(image)] = row["image_sha256"]
            hashes[str(label)] = digest(ROOT / label)
        baseline = coco["models"]["coco_pretrained"]
        config.update(
            cpu_threads=coco["torch_num_threads"], mosaic=mosaic,
            coco_test_manifest=test_images, quality_file_hashes=hashes,
            downloads=[{"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt",
                        "path": baseline["checkpoint"], "sha256": baseline["checkpoint_sha256"]}],
        )
    elif use_gpu:
        cpu_receipt = load(f"{base}/kaggle-inference-run.json")
        if (cpu_receipt["status"] != "completed" or cpu_receipt["device"] != "cpu"
                or any(report["device"] != "cpu" or report["kaggle_url"] != cpu_receipt["kaggle_url"]
                       for report in (cpu_benchmark, external))
                or cpu_receipt["snapshot"] != reference["snapshot"]
                or dataset_snapshot(ROOT / "dataset") != reference["snapshot"]):
            raise ValueError("The GPU job requires the recorded Kaggle CPU run and the same dataset snapshot")
        if (cpu_benchmark["models"].keys() != weights.keys()
                or any(cpu_benchmark["models"][name]["checkpoint_sha256"] != item["sha256"]
                       or cpu_benchmark["models"][name]["resolution"] != item["resolution"]
                       for name, item in weights.items())
                or external["checkpoint_sha256"] != weights["yolov26m"]["sha256"]):
            raise ValueError("The CPU benchmark and mounted training checkpoints differ")
        expected_protocol = {
            "warmup_calls_per_model": 3, "repeats": 3, "samples_per_model": 30,
        }
        if (any(cpu_benchmark[key] != value for key, value in expected_protocol.items())
                or len(cpu_benchmark["image_files"]) != 10
                or external["confidence"] != 0.25 or external["imgsz"] != 640):
            raise ValueError("The CPU reference uses a different inference protocol")
        config["latency_image_hashes"] = {path: digest(ROOT / path) for path in config["latency_images"]}
        config["cpu_benchmark"] = cpu_benchmark
        config["cpu_external"] = {
            **{key: external[key] for key in ("checkpoint_sha256", "confidence", "imgsz")},
            "image": {key: external["image"][key]
                      for key in ("sha256", "samples", "mean_ms", "median_ms", "p95_ms")},
            "video": {key: external["video"][key]
                      for key in ("sha256", "samples", "mean_ms", "median_ms", "p95_ms",
                                  "unique_frames", "repeats", "warmup_per_pass")},
        }
    else:
        baseline = load(f"{base}/coco-vs-custom-yolo26m-common-test.json")["models"]["coco_pretrained"]
        config["mosaic"] = load(f"{base}/qualitative-mosaic.json")
        config["downloads"].append(
            {"url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt",
             "path": baseline["checkpoint"], "sha256": baseline["checkpoint_sha256"]})
    packed = io.BytesIO()
    evaluation = ROOT / "src/evaluation"
    with ZipFile(packed, "w", ZIP_DEFLATED) as archive:
        for path in sorted(evaluation.rglob("*.py")):
            archive.write(path, path.relative_to(ROOT))
        for name in ("train.py", "evaluate.py"):
            archive.write(Path(__file__).with_name(name), name)
        archive.writestr("config.json", json.dumps(config))
    encoded = base64.b64encode(packed.getvalue()).decode("ascii")
    output.mkdir(parents=True, exist_ok=True)
    bootstrap = f'''import base64
import io
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

source = Path("/tmp/udm-evaluation-source")
with ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as bundle:
    bundle.extractall(source)
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "ultralytics==8.4.183", "rfdetr[train]==1.11.2", "pytorch-lightning==2.6.6",
                "PyYAML==6.0.3"], check=True)
sys.path.insert(0, str(source))
from evaluate import run
run(json.loads((source / "config.json").read_text()))
'''
    (output / "job.py").write_text(bootstrap)
    metadata = {"id": slug, "title": f"UDM {job} on {device.upper()}", "code_file": "job.py",
                "language": "python", "kernel_type": "script", "is_private": True,
                "enable_gpu": use_gpu, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": [reference["dataset"]],
                "kernel_sources": sorted(set(sources.values())), "competition_sources": []}
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return slug


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--suite", choices=["latency", "quality"], default="latency")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.owner, args.output, args.device, args.suite))
