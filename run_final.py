# Author: Preethi Nanjunda Swamy (AIM 5007).
# An AI coding assistant drafted this file from the author's directions.
# The author specified the models, the leaf-grouped split, the ablations,
# Grad-CAM, and the PlantDoc test, and reviewed the saved metrics.
# Directions: prompts/author_directions.md.

"""Final-stage training. Open this file in VS Code and press Run.

The play button is at the top right of the editor. Completed runs are skipped,
so stopping the script and running it again continues from the next unfinished model.

Do not start this while another training job is already running.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
(ROOT / ".mplconfig").mkdir(exist_ok=True)


def _training_already_running() -> bool:
    """True when a final-stage or training process is already using the GPU."""
    try:
        found = subprocess.run(
            ["pgrep", "-fl", "plant_disease.train|plant_disease.run_final"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return False
    this = str(os.getpid())
    for line in found.stdout.splitlines():
        if this in line.split()[:1]:
            continue
        if "plant_disease.train" in line or "plant_disease.run_final" in line:
            return True
    return False


def main() -> None:
    if _training_already_running():
        raise SystemExit(
            "Training is already running. Leave that job in place. "
            "Starting this file now would run a second copy on the same GPU."
        )
    if sys.platform == "darwin":
        # Keep the Mac awake while this process is alive.
        subprocess.Popen(
            ["caffeinate", "-i", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    from plant_disease.run_final import main as run_final

    run_final()


if __name__ == "__main__":
    main()
