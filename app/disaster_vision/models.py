"""Load the verified checkpoints from the Kaggle training runs."""

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

import gradio as gr
from ultralytics import YOLO

from .config import MODEL_CACHE_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = json.loads(Path(__file__).with_name("kaggle_checkpoints.json").read_text(encoding="utf-8"))
LOGGER = logging.getLogger(__name__)


def _matches_checkpoint(path, sha256):
    if not path.is_file():
        return False
    with path.open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, "sha256").hexdigest() == sha256


def _download_checkpoint(model_variant, checkpoint, output, directory):
    env = None
    if os.getenv("HF_SPACE_ID") or os.getenv("SPACE_ID"):
        token = os.getenv("KAGGLE_API_TOKEN", "").strip()
        if not token:
            raise gr.Error("KAGGLE_API_TOKEN is missing from this Space. Add it under Settings → Variables and secrets.")
        env = {**os.environ, "KAGGLE_API_TOKEN": token, "KAGGLE_CONFIG_DIR": directory}

    try:
        subprocess.run(
            [
                sys.executable, "-m", "kaggle", "kernels", "output", checkpoint["kernel"],
                "--path", directory, "--file-pattern", f"^{re.escape(output.as_posix())}$", "--quiet",
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=True,
        )
    except subprocess.TimeoutExpired:
        reason = "The Kaggle download timed out."
    except OSError:
        reason = "The app could not start the Kaggle CLI."
    except subprocess.CalledProcessError as exc:
        # The CLI can include signed download URLs in its error output.
        details = f"{exc.stdout}\n{exc.stderr}".casefold()
        if "permission 'kernels.get' was denied" in details:
            reason = "The Kaggle account cannot access this private training notebook."
        elif any(marker in details for marker in ("generate new token", "invalid credentials", "401 client error")):
            reason = "Kaggle did not accept the credentials. Check the KAGGLE_API_TOKEN secret."
        elif any(marker in details for marker in ("connectionerror", "timed out", "name resolution", "sslerror")):
            reason = "The app could not connect to Kaggle or its download server."
        else:
            status = re.search(r"\b([45]\d{2}) (?:client|server) error\b", details)
            reason = f"Kaggle returned HTTP {status[1]}." if status else f"Kaggle CLI exit code {exc.returncode}."
    else:
        return

    LOGGER.warning("Kaggle checkpoint download failed for %s: %s", model_variant, reason)
    raise gr.Error(f"Could not download {model_variant} from Kaggle. {reason}") from None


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
        downloaded = Path(directory) / output
        try:
            _download_checkpoint(model_variant, checkpoint, output, directory)
        except gr.Error:
            mirror = checkpoint.get("mirror")
            if mirror is None:
                raise
            downloaded.parent.mkdir(parents=True, exist_ok=True)
            try:
                with urlopen(mirror, timeout=30) as response, downloaded.open("wb") as file:
                    shutil.copyfileobj(response, file)
            except (OSError, HTTPException):
                raise gr.Error(f"Could not download {model_variant} from Kaggle or its GitHub mirror.") from None
        if not _matches_checkpoint(downloaded, sha256):
            raise gr.Error(f"The downloaded checkpoint for {model_variant} did not match its recorded SHA-256.")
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
