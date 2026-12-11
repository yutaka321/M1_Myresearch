"""Import each direct dependency and check the original scripts' syntax."""

import importlib
import json
import py_compile
import sys
import tempfile
from pathlib import Path

MODULES = (
    "numpy", "scipy", "matplotlib", "pyroomacoustics", "pesq", "mir_eval",
    "japanize_matplotlib", "pandas", "openpyxl", "pystoi", "optuna",
)
ROOT = Path(__file__).resolve().parents[2]


def main():
    imports = {}
    for name in MODULES:
        try:
            importlib.import_module(name)
        except Exception as error:
            imports[name] = f"{type(error).__name__}: {error}"
        else:
            imports[name] = "ok"

    compiled = {}
    with tempfile.TemporaryDirectory() as directory:
        for name in ("1123_スピーカー真円形.py", "1123_スピーカー真円形_optuna.py"):
            try:
                py_compile.compile(
                    str(ROOT / name), str(Path(directory) / "check.pyc"), doraise=True
                )
            except py_compile.PyCompileError as error:
                compiled[name] = str(error)
            else:
                compiled[name] = "ok"

    print(json.dumps({"imports": imports, "syntax": compiled}, ensure_ascii=False))
    return int(any(value != "ok" for value in (*imports.values(), *compiled.values())))


if __name__ == "__main__":
    sys.exit(main())
