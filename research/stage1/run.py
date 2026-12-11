"""Run a Python experiment and keep its logs even if it fails."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import distributions
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, encoding="utf-8"
    ).strip()


def run(args):
    script = (ROOT / args.script).resolve()
    if not script.is_file() or not script.is_relative_to(ROOT):
        raise ValueError("The script must be a file inside the repository")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-u", str(script.relative_to(ROOT)), *args.script_args]
    environment = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(output / "matplotlib"),
        "XDG_CACHE_HOME": str(output / "cache"),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    (output / "cache").mkdir()
    record = {
        "schema_version": 1,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "cwd": str(ROOT),
        "command": command,
        "timeout_seconds": args.timeout,
        "git_head": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": dict(sorted((dist.metadata["Name"], dist.version)
                                for dist in distributions())),
        "stdout": "stdout.txt",
        "stderr": "stderr.txt",
    }
    with (output / "stdout.txt").open("w") as stdout, (output / "stderr.txt").open("w") as stderr:
        start = perf_counter()
        try:
            process = subprocess.run(
                command, cwd=ROOT, env=environment, stdout=stdout, stderr=stderr,
                timeout=args.timeout, check=False,
            )
        except subprocess.TimeoutExpired as error:
            status, code = "timeout", 124
            print(error, file=stderr)
        except OSError as error:
            status, code = "launch_error", 1
            print(error, file=stderr)
        else:
            code = process.returncode
            status = "success" if code == 0 else "failure"
        finally:
            elapsed = perf_counter() - start

    record.update(status=status, exit_code=code, elapsed_seconds=elapsed)
    temporary_record = output / "run.json.tmp"
    temporary_record.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
    temporary_record.replace(output / "run.json")
    print(f"{status}: {output / 'run.json'}")
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("output", type=Path)
    parser.add_argument("script", type=Path)
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    sys.exit(run(args))
