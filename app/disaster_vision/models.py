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
from urllib.error import HTTPError
from urllib.request import urlopen

import gradio as gr
import httpx
from ultralytics import YOLO

from .config import MODEL_CACHE_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = json.loads(Path(__file__).with_name("kaggle_checkpoints.json").read_text(encoding="utf-8"))
KAGGLE_OUTPUT_API = "https://api.kaggle.com/v1/kernels.KernelsApiService/ListKernelSessionOutput"
LOGGER = logging.getLogger(__name__)


def _matches_checkpoint(path, sha256):
    if not path.is_file():
        return False
    with path.open("rb") as checkpoint:
        return hashlib.file_digest(checkpoint, "sha256").hexdigest() == sha256


def _copy_download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=30) as response, destination.open("wb") as file:
        shutil.copyfileobj(response, file)


def _download_with_api(checkpoint, token, destination):
    owner, slug, version = checkpoint["kernel"].split("/")
    request = {"userName": owner, "kernelSlug": slug, "versionLabel": f"v{version}", "pageSize": 200}
    try:
        with httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=30) as client:
            while True:
                response = client.post(KAGGLE_OUTPUT_API, json=request)
                response.raise_for_status()
                page = response.json()
                status = page.get("code")
                if isinstance(status, int) and 400 <= status < 600:
                    raise gr.Error(f"Kaggle returned HTTP {status} while listing the training outputs.")
                url = next(
                    (file["url"] for file in page.get("files", []) if file["fileName"] == checkpoint["output"]),
                    None,
                )
                if url:
                    break
                page_token = page.get("nextPageToken")
                if not page_token:
                    raise gr.Error("Kaggle listed the notebook but did not find the recorded checkpoint.")
                request["pageToken"] = page_token
    except httpx.HTTPStatusError as exc:
        raise gr.Error(f"Kaggle returned HTTP {exc.response.status_code} while listing the training outputs.") from None
    except httpx.RequestError:
        raise gr.Error("The Space could not connect to the Kaggle API to list the training outputs.") from None
    except (ValueError, AttributeError, KeyError, TypeError):
        raise gr.Error("Kaggle returned an invalid list of training outputs.") from None

    try:
        _copy_download(url, destination)
    except HTTPError as exc:
        raise gr.Error(f"Kaggle listed the checkpoint, but its file server returned HTTP {exc.code}.") from None
    except (OSError, HTTPException):
        raise gr.Error("Kaggle listed the checkpoint, but the file transfer failed.") from None


def _download_with_cli(model_variant, checkpoint, directory):
    try:
        subprocess.run(
            [
                sys.executable, "-m", "kaggle", "kernels", "output", checkpoint["kernel"],
                "--path", directory, "--file-pattern", f"^{re.escape(checkpoint['output'])}$", "--quiet",
            ],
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
            token = os.getenv("KAGGLE_API_TOKEN", "").strip()
            if token:
                _download_with_api(checkpoint, token, downloaded)
            elif os.getenv("HF_SPACE_ID") or os.getenv("SPACE_ID"):
                raise gr.Error("KAGGLE_API_TOKEN is missing from this Space. Add it under Settings → Variables and secrets.")
            else:
                _download_with_cli(model_variant, checkpoint, directory)
        except gr.Error:
            mirror = checkpoint.get("mirror")
            if mirror is None:
                raise
            try:
                _copy_download(mirror, downloaded)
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
