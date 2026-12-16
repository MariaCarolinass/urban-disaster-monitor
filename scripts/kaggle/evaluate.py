"""Run the thesis inference protocol using mounted Kaggle checkpoints."""

from copy import deepcopy
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_report(folder, name, report, runtime):
    (folder / name).write_text(json.dumps({**report, **runtime}, indent=2) + "\n")


def comparable_timings(cpu, gpu):
    keys = ("mean_ms", "median_ms", "p95_ms")
    return {
        "cpu": {key: cpu[key] for key in keys},
        "gpu": {key: gpu[key] for key in keys},
        "mean_cpu_to_gpu_ratio": cpu["mean_ms"] / gpu["mean_ms"],
    }


def compare_devices(config, benchmark, external):
    cpu = config["cpu_benchmark"]
    if (cpu["image_files"] != benchmark["image_files"] or cpu["models"].keys() != benchmark["models"].keys()
            or any(cpu[key] != benchmark[key] for key in ("warmup_calls_per_model", "repeats", "samples_per_model"))):
        raise ValueError("The CPU and GPU validation benchmarks used different protocols")
    models = {}
    for name, gpu in benchmark["models"].items():
        reference = cpu["models"][name]
        if any(reference[key] != gpu[key] for key in ("checkpoint_sha256", "resolution")):
            raise ValueError(f"Cannot compare CPU and GPU checkpoints or resolutions for {name}")
        models[name] = comparable_timings(reference, gpu)

    cpu_external = config["cpu_external"]
    if any(cpu_external[key] != external[key] for key in ("checkpoint_sha256", "confidence", "imgsz")):
        raise ValueError("The external inference runs used different checkpoints or settings")
    if (any(cpu_external[key]["sha256"] != external[key]["sha256"]
            or cpu_external[key]["samples"] != external[key]["samples"] for key in ("image", "video"))
            or any(cpu_external["video"][key] != external["video"][key]
                   for key in ("unique_frames", "repeats", "warmup_per_pass"))):
        raise ValueError("The CPU and GPU runs used different media or pass counts")
    return {
        "cpu_kaggle_url": cpu["kaggle_url"],
        "cpu_baseline": {key: cpu[key] for key in ("cpu_model", "torch_num_threads", "torch_version")},
        "models": models,
        "external": {kind: comparable_timings(cpu_external[kind], external[kind]) for kind in ("image", "video")},
    }


def render_mosaic(images, detections, manifest, classes):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    from src.evaluation.plotting.detection_figures import draw_predictions, iou, label_boxes, mosaic

    rendered = []
    totals = {"annotations": 0, "matched_annotations": 0, "unmatched_predictions": 0}
    for row, image, predictions in zip(manifest["selected"], images, detections, strict=True):
        references = label_boxes(WORK / row["path"], *image.size)
        overlaps = np.array([
            [iou(box, d["bbox_xyxy"]) if classes[label] == d["class"] else 0.0 for d in predictions]
            for label, box in references
        ]).reshape(len(references), len(predictions))
        reference_index, prediction_index = linear_sum_assignment(-100 * (overlaps >= 0.5).astype(int) - overlaps)
        matches = {j: float(overlaps[i, j]) for i, j in zip(reference_index, prediction_index) if overlaps[i, j] >= 0.5}
        for i, prediction in enumerate(predictions):
            prediction["annotation_iou"] = round(matches.get(i, 0.0), 3)
        row.update(detections=predictions, annotation_count=len(references), matched_annotation_count=len(matches),
                   matched_classes=sorted({predictions[i]["class"] for i in matches}))
        totals["annotations"] += len(references)
        totals["matched_annotations"] += len(matches)
        totals["unmatched_predictions"] += len(predictions) - len(matches)
        rendered.append(draw_predictions(image, predictions))
    manifest["annotation_matching"].update(totals)
    return mosaic(rendered)


def evaluate_quality(config, folder, runtime, medium):
    from matplotlib.font_manager import FontProperties, findfont
    from PIL import Image
    from ultralytics import YOLO

    from src.evaluation import coco_comparison
    from src.evaluation.plotting import detection_figures
    from src.evaluation.plotting.detection_figures import detections_from_result, mosaic

    figures = WORK / "figures"
    figures.mkdir(exist_ok=True)
    if not detection_figures.FONT.is_file():
        detection_figures.FONT = Path(findfont(FontProperties(family="DejaVu Sans", weight="bold")))

    device = runtime["device"]
    suffix = "-gpu" if device.startswith("cuda:") else ""
    manifest = deepcopy(config["mosaic"])
    manifest["mosaic_device"] = device
    images = [Image.open(WORK / row["path"]).convert("RGB") for row in manifest["selected"]]
    confidence = manifest["mosaic_confidence_threshold"]
    predicted = medium.predict(images, threshold=confidence)
    rfdetr_detections = [
        [{"class": config["classes"][int(c)], "confidence": float(s), "bbox_xyxy": box.tolist()}
         for c, s, box in zip(result.class_id, result.confidence, result.xyxy, strict=True)]
        for result in predicted
    ]
    rfdetr_mosaic = render_mosaic(images, rfdetr_detections, manifest, config["classes"])
    mosaic(images).save(figures / f"mosaico_dataset{suffix}.png")
    rfdetr_name = "mosaico_anotacoes-rfdetrmedium-gpu.png" if suffix else "mosaico_anotacoes.png"
    rfdetr_mosaic.save(figures / rfdetr_name)
    write_report(folder, f"qualitative-mosaic{suffix}.json", manifest, runtime)

    if suffix:
        item = config["weights"]["yolov26m"]
        yolo = YOLO(str(WORK / item["path"]))
        results = yolo.predict(images, conf=confidence, imgsz=item["resolution"], device=device,
                               quantize=32, verbose=False)
        yolo_manifest = deepcopy(config["mosaic"])
        yolo_manifest.update(model=item["path"], model_sha256=item["sha256"], mosaic_model="YOLO26 Medium",
                             mosaic_input_size=item["resolution"], mosaic_device=device,
                             mosaic_library=f"Ultralytics {runtime['ultralytics_version']}")
        yolo_mosaic = render_mosaic(
            images, [detections_from_result(result) for result in results], yolo_manifest, config["classes"],
        )
        yolo_mosaic.save(figures / "mosaico_anotacoes-yolo26m-gpu.png")
        write_report(folder, "qualitative-mosaic-yolo26m-gpu.json", yolo_manifest, runtime)

    report_name = f"coco-vs-custom-yolo26m-common-test{suffix}.json"
    comparison = coco_comparison.run(
        split="test", device=runtime["device"], batch=8, threads=runtime["torch_num_threads"],
        output=folder / report_name, figures_dir=figures if suffix else None,
    )
    if suffix and comparison["dataset"]["images"] != config["coco_test_manifest"]:
        raise ValueError("The five-class test dataset differs from the recorded reference")
    write_report(folder, report_name, comparison, runtime)


def run(config):
    target_device = config.get("device", "cpu")
    if target_device not in {"cpu", "cuda:0"}:
        raise ValueError(f"Unsupported inference device: {target_device}")
    use_gpu = target_device == "cuda:0"
    quality_only = config.get("suite") == "quality"
    if quality_only and not use_gpu:
        raise ValueError("The separate quality job requires a CUDA device")
    os.chdir(WORK)
    os.environ["UDM_PROJECT_ROOT"] = str(WORK)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["YOLO_CONFIG_DIR"] = str(WORK / "ultralytics-config")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[0] if use_gpu else ""

    import cv2
    import torch
    from rfdetr import RFDETRMedium, RFDETRNano
    from ultralytics import YOLO

    from src.evaluation import external_inference
    from train import dataset_snapshot, find_dataset

    device = torch.device(target_device)
    gpu_details = {}
    if use_gpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("The benchmark requires one visible CUDA GPU")
        gpu = torch.cuda.get_device_properties(device)
        if "T4" not in gpu.name:
            raise RuntimeError(f"The benchmark requires an NVIDIA Tesla T4, got {gpu.name}")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        gpu_details = {"gpu_model": gpu.name, "gpu_vram_bytes": gpu.total_memory,
                       "cuda_version": torch.version.cuda, "cuda_synchronized": True,
                       "precision": "FP32"}
        print(gpu_details, flush=True)

    dataset = find_dataset(config["dataset"])
    if not use_gpu and dataset_snapshot(dataset) != config["snapshot"]:
        raise RuntimeError("Mounted dataset differs from the training snapshot")
    (WORK / "dataset").symlink_to(dataset, target_is_directory=True)
    if use_gpu:
        expected_hashes = config["quality_file_hashes"] if quality_only else config["latency_image_hashes"]
        for path, expected_hash in expected_hashes.items():
            if digest(WORK / path) != expected_hash:
                raise ValueError(f"Input differs from the CPU reference: {path}")

    by_filename = {}
    for filename in ("best.pt", "checkpoint_best_total.pth"):
        by_filename.update({digest(p): p for p in INPUT.rglob(filename)})
    for name, item in config["weights"].items():
        source = by_filename.get(item["sha256"])
        if source is None:
            raise FileNotFoundError(f"Missing mounted checkpoint {name} ({item['sha256']})")
        target = WORK / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source)

    for item in config["downloads"]:
        target = WORK / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(item["url"], target)
        if digest(target) != item["sha256"]:
            raise ValueError(f"Byte mismatch for {item['path']}")

    folder = WORK / "models/comparisons"
    folder.mkdir(exist_ok=True, parents=True)
    affinity = sorted(os.sched_getaffinity(0))
    requested_threads = (config["cpu_threads"] if quality_only else
                         config["cpu_benchmark"]["torch_num_threads"] if use_gpu else 8)
    threads = min(requested_threads, len(affinity))
    torch.set_num_threads(threads)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    runtime = {
        "execution_environment": "Kaggle Notebooks", "kaggle_url": config["kaggle_url"],
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": target_device, "cpu_model": cpu, "cpu_affinity": affinity,
        "hardware": platform.machine(), "platform": platform.platform(),
        "python_version": platform.python_version(), "torch_version": torch.__version__,
        "rfdetr_version": "1.11.2", "ultralytics_version": "8.4.183", "torch_num_threads": threads,
        "dataset_verification": "evaluation input SHA-256" if use_gpu else "full dataset snapshot SHA-256",
        **gpu_details,
    }
    print(runtime, flush=True)

    if quality_only:
        item = config["weights"]["rfdetrmedium"]
        medium = RFDETRMedium(pretrain_weights=str(WORK / item["path"]), resolution=item["resolution"],
                             device=target_device, num_classes=len(config["classes"]))
        evaluate_quality(config, folder, runtime, medium)
        write_report(folder, "kaggle-quality-gpu-run.json",
                     {"status": "completed", "snapshot": config["snapshot"]}, runtime)
        return

    image_files = config["latency_images"]
    images = [cv2.imread(str(WORK / path)) for path in image_files]
    if len(images) != 10 or any(image is None for image in images):
        raise ValueError("Missing one of the ten benchmark images")
    rgb = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]
    measured = {}
    medium = None
    for name, item in config["weights"].items():
        checkpoint, resolution = str(WORK / item["path"]), item["resolution"]
        if name.startswith("yolo"):
            family, inputs = "YOLO", images
            model = YOLO(checkpoint)

            def predict(image):
                model.predict(image, imgsz=resolution, conf=0.25, device=target_device,
                              quantize=32, verbose=False, save=False)
        else:
            family, inputs = "RF-DETR", rgb
            model_class = RFDETRNano if name.endswith("nano") else RFDETRMedium
            model = model_class(pretrain_weights=checkpoint, resolution=resolution, device=target_device,
                                num_classes=len(config["classes"]))

            def predict(image):
                model.predict(image, threshold=0.25)
        for image in inputs[:3]:
            predict(image)
        samples = []
        for _ in range(3):
            for image in inputs:
                _, elapsed = external_inference.timed_predict(predict, image, device)
                samples.append(elapsed)
        stats = external_inference.stats(samples)
        measured[name] = {"family": family, "resolution": resolution, "samples_ms": samples,
                          **{key: stats[key] for key in ("mean_ms", "median_ms", "p95_ms")},
                          "checkpoint": item["path"],
                          "checkpoint_sha256": item["sha256"]}
        print(name, measured[name]["mean_ms"], flush=True)
        if use_gpu:
            del model
            torch.cuda.empty_cache()
        elif name == "rfdetrmedium":
            medium = model
    benchmark = {
        "source": "scripts/kaggle/evaluate.py", "image_files": image_files,
        "images": 10, "warmup_calls_per_model": 3, "repeats": 3, "samples_per_model": 30,
        "timing_scope": "predict call; includes preprocessing, network, postprocessing; excludes loading and drawing",
        "models": measured,
    }
    suffix = "-gpu" if use_gpu else ""
    write_report(folder, f"model-inference-times{suffix}.json", benchmark, runtime)

    if use_gpu:
        external_path = folder / "external-inference-gpu.json"
        external_inference.run(threads=threads, output=external_path, device=target_device,
                               video_metadata=config["video_metadata"])
        external = json.loads(external_path.read_text())
        comparison = compare_devices(config, benchmark, external)
        write_report(folder, external_path.name, external, runtime)
        write_report(folder, "cpu-vs-gpu-inference.json", comparison, runtime)
        write_report(folder, "kaggle-inference-gpu-run.json",
                     {"status": "completed", "snapshot": config["snapshot"]}, runtime)
        return

    evaluate_quality(config, folder, runtime, medium)

    from PIL import Image
    from src.evaluation.plotting.detection_figures import draw_predictions

    figures = WORK / "figures"
    external_path = folder / "external-inference.json"
    external_inference.run(threads=threads, output=external_path, video_metadata=config["video_metadata"])
    report = json.loads(external_path.read_text())
    write_report(folder, external_path.name, report, {**runtime, "cpu": cpu})
    draw_predictions(Image.open(external_inference.IMAGE), report["image"]["detections"]).save(
        figures / "imagem_externa_deteccao.png")
    cap = cv2.VideoCapture(str(external_inference.VIDEO))
    try:
        for frame_number, name in [(240, "video_deteccao_visibilidade.png"), (336, "video_deteccao_baixa_luminosidade.png")]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Missing frame {frame_number}")
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw_predictions(image, report["video"]["frames"][frame_number]["detections"]).save(figures / name)
    finally:
        cap.release()
    write_report(folder, "kaggle-inference-run.json", {"status": "completed", "snapshot": config["snapshot"]}, runtime)
