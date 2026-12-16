"""Load the verified checkpoints from the Kaggle training runs."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
from ultralytics import YOLO

from .config import MODEL_CACHE_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = json.loads(Path(__file__).with_name("kaggle_checkpoints.json").read_text(encoding="utf-8"))


def _matches_checkpoint(path, sha256):
    if not path.is_file():
        return False
    with path.open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, "sha256").hexdigest() == sha256


def get_model_path(model_variant):
    checkpoint = CHECKPOINTS[model_variant]
    sha256 = checkpoint["sha256"]
    output = Path(checkpoint["output"])
    local = PROJECT_ROOT / checkpoint["local_path"]
    if _matches_checkpoint(local, sha256):
        return str(local)

    cached = MODEL_CACHE_DIR / f"{model_variant}-{sha256}{output.suffix}"
    if _matches_checkpoint(cached, sha256):
        return str(cached)

    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL_CACHE_DIR) as directory:
        try:
            subprocess.run(
                [
                    sys.executable, "-m", "kaggle", "kernels", "output", checkpoint["kernel"],
                    "--path", directory, "--file-pattern", f"^{re.escape(output.as_posix())}$", "--quiet",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=300,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            raise gr.Error(
                f"Could not download {model_variant} from Kaggle. "
                "Check that the app can access the training notebook with its Kaggle credentials."
            ) from None

        downloaded = Path(directory) / output
        if not _matches_checkpoint(downloaded, sha256):
            raise gr.Error(f"Kaggle did not return the expected checkpoint for {model_variant}.")
        downloaded.replace(cached)

    return str(cached)


@lru_cache(maxsize=1)
def get_yolo_model(variant):
    return YOLO(get_model_path(variant))


@lru_cache(maxsize=1)
def get_rfdetr_model(variant="nano"):
    model_variant = f"rfdetr{variant}"
    checkpoint = CHECKPOINTS[model_variant]
    try:
        if variant == "nano":
            from rfdetr import RFDETRNano as model_class
        else:
            from rfdetr import RFDETRMedium as model_class
    except ImportError as exc:
        raise RuntimeError(
            "RF-DETR is not installed. Run `pip install -r app/requirements.txt` first."
        ) from exc

    return model_class(
        pretrain_weights=get_model_path(model_variant),
        resolution=checkpoint["resolution"],
        num_classes=checkpoint["num_classes"],
    )
