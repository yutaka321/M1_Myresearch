"""Run the existing Optuna simulator once at its enqueued parameters."""

import ast
import json
from pathlib import Path
import runpy


if __name__ == "__main__":
    original = Path(__file__).resolve().parents[2] / "1123_スピーカー真円形_optuna.py"
    syntax = ast.parse(original.read_text(encoding="utf-8"))
    parameters = next(
        ast.literal_eval(node.value)
        for node in ast.walk(syntax)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "known_params"
                for target in node.targets)
    )
    simulator = runpy.run_path(str(original))
    metrics = simulator["run_simulation"](parameters)
    print(json.dumps({"parameters": parameters, "metrics": metrics}, indent=2, allow_nan=False))
