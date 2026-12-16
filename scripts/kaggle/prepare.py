"""Prepare or submit an Urban Disaster Monitor training job."""

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from train import MODELS, dataset_snapshot


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_DATASET = "mariacsoares/urban-disaster-object-detection-dataset"
SLUG = r"[a-z0-9][a-z0-9_-]*"


def run_name(config):
    job_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    return f"udm-{config['model']}-{job_hash}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Your Kaggle username.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--job", dest="model", choices=MODELS, help="Select one model to train.")
    target.add_argument("--model", choices=MODELS, help="Alias for --job.")
    target.add_argument("--jobs", nargs=2, choices=MODELS, help="Train two models in sequence.")
    parser.add_argument("--epochs", required=True, type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16), default=4)
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Kaggle dataset owner/slug.")
    parser.add_argument("--local-dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--submit", action="store_true", help="Send to Kaggle and start training.")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.seed <= 2**32 - 1:
        parser.error("Use a positive epoch count and a seed in [0, 4294967295].")
    if not re.fullmatch(SLUG, args.owner) or not re.fullmatch(f"{SLUG}/{SLUG}", args.dataset):
        parser.error("Use a Kaggle username for --owner and owner/slug for --dataset.")
    if args.jobs and args.jobs[0] == args.jobs[1]:
        parser.error("--jobs requires two different models.")

    try:
        snapshot = dataset_snapshot(args.local_dataset)
    except (OSError, ValueError) as error:
        parser.error(f"Invalid --local-dataset: {error}")
    source = (HERE / "train.py").read_text(encoding="utf-8")
    common = {
        "epochs": args.epochs, "seed": args.seed, "batch": args.batch,
        "dataset": args.dataset, "snapshot": snapshot,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }
    configs = [{"model": model, **common} for model in (args.jobs or [args.model])]
    for config in configs:
        config["run_name"] = run_name(config)
    if args.jobs:
        wrapper = (HERE / "batch.py").read_text(encoding="utf-8")
        script = f'{wrapper}\n\nif __name__ == "__main__":\n    run_batch({source!r}, {configs!r})\n'
        batch_hash = hashlib.sha256(script.encode()).hexdigest()[:12]
        name = f"udm-{'-'.join(args.jobs)}-{batch_hash}"
    else:
        config = configs[0]
        script = f'{source}\n\nif __name__ == "__main__":\n    run({config!r})\n'
        name = config["run_name"]
    job_id = f"{args.owner}/{name}"
    folder = ROOT / "notebooks" / "generated" / "kaggle" / args.owner / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "train.py").write_text(script, encoding="utf-8")
    metadata = {
        "id": job_id, "title": name.replace("-", " "), "code_file": "train.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "dataset_sources": [args.dataset],
    }
    (folder / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    cli = shutil.which("kaggle")
    if cli is None:
        candidate = Path(sys.executable).with_name("kaggle")
        if candidate.is_file():
            cli = str(candidate)
    command = [
        cli or "kaggle", "kernels", "push", "-p", str(folder),
        "--accelerator", "NvidiaTeslaT4", "--timeout", "43200",
    ]
    print(f"Job: {job_id}\nBundle: {folder}\nDataset: {snapshot}", flush=True)
    if args.submit:
        if cli is None:
            parser.error("Install the Kaggle CLI and authenticate before using --submit.")
        subprocess.run(command, check=True)
    else:
        print(shlex.join(command))
    print(shlex.join([cli or "kaggle", "kernels", "status", job_id]))
    print(shlex.join([cli or "kaggle", "kernels", "output", job_id, "-p", str(folder / "output")]))


if __name__ == "__main__":
    main()
