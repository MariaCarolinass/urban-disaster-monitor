"""Run two model jobs in isolated processes inside one Kaggle session."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def run_batch(source, configs, working=Path("/kaggle/working")):
    batch = []
    with TemporaryDirectory(prefix="udm-workers-") as directory:
        for config in configs:
            model = config["model"]
            print(f"Starting {model}", flush=True)
            script = Path(directory) / f"{model}.py"
            script.write_text(
                f'{source}\n\nif __name__ == "__main__":\n    run({config!r})\n',
                encoding="utf-8",
            )
            result = subprocess.run([sys.executable, "-u", str(script)], check=False)
            record = working / "run.json"
            run_dir = working / config["run_name"]
            run_dir.mkdir(exist_ok=True)
            if record.is_file():
                record.replace(run_dir / "run.json")
            batch.append({"model": model, "run_dir": run_dir.name, "exit_code": result.returncode})
            (working / "batch.json").write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
            print(f"{model} exited with code {result.returncode}", flush=True)
