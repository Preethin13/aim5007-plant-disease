# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Run the final-stage seeds, ablations, PlantDoc evaluation, and documents.

Completed runs are skipped, so this can be started again after an interruption.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "bin" / "python"
SEEDS = (7, 123)
ALL_SEEDS = (42, 7, 123)


def _run(args: list[str]) -> None:
    command = [str(PY), "-m", *args]
    print("\n$", " ".join(command), flush=True)
    env = os.environ.copy()
    env["MPLCONFIGDIR"] = str(ROOT / ".mplconfig")
    completed = subprocess.run(command, cwd=ROOT, env=env)
    if completed.returncode != 0:
        raise SystemExit(f"Command failed ({completed.returncode}): {' '.join(command)}")


def _train(model: str, seed: int, run_name: str, extra: list[str] | None = None) -> None:
    args = [
        "plant_disease.train",
        "--model",
        model,
        "--seed",
        str(seed),
        "--run-name",
        run_name,
    ]
    if extra:
        args.extend(extra)
    _run(args)


def main() -> None:
    _run(["plant_disease.attention_report"])
    for model in ("efficientnet_b0", "resnet50", "baseline"):
        _run(["plant_disease.plantdoc", "--run", model, "--model", model])

    for seed in SEEDS:
        for model in ("efficientnet_b0", "resnet50", "baseline"):
            _train(model, seed, f"final/{model}_seed{seed}")

    ablations = [
        ("scratch", ["--from-scratch"]),
        ("noaug", ["--no-augment"]),
        ("noweight", ["--no-class-weights"]),
        ("head", ["--freeze-depth", "head"]),
        ("last", ["--freeze-depth", "last"]),
        ("n50", ["--max-train-per-class", "50"]),
        ("n200", ["--max-train-per-class", "200"]),
        ("strong", ["--strong-augment"]),
    ]
    for seed in ALL_SEEDS:
        for name, extra in ablations:
            _train("efficientnet_b0", seed, f"ablation/{name}_s{seed}", extra)

    for seed in ALL_SEEDS:
        for model in ("efficientnet_b0", "resnet50", "baseline"):
            run = model if seed == 42 else f"final/{model}_seed{seed}"
            _run(["plant_disease.plantdoc", "--run", run, "--model", model])
        _run(
            [
                "plant_disease.plantdoc",
                "--run",
                f"ablation/strong_s{seed}",
                "--model",
                "efficientnet_b0",
            ]
        )

    _run(["plant_disease.final_summary"])
    _run(["build_final_docs"])
    print("final stage complete", flush=True)


if __name__ == "__main__":
    main()
