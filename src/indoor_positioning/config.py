"""Paths for the Python scripts.

The defaults assume an editable install (pip install -e .) so Python can
locate the repository from this file.
"""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]

# Set RADARLRP_DATA if you keep demo/, raytrace/ and pso/ outside data/.
# The MATLAB ray tracer always uses the repository's data/ directory.
DATA_DIR = str(Path(os.environ.get("RADARLRP_DATA", REPO_DIR / "data")))

# Python and MATLAB share the LRP coordinates in the repository, even when
# RADARLRP_DATA points elsewhere.
PLACEMENTS_FILE = str(REPO_DIR / "data" / "lrp_placements.json")

# plot_common.py saves figures and tables in part1/ or part2/ under PAPER_DIR.
# It falls back to OUTPUT_DIR if the target directory is missing.
PAPER_DIR = str(Path(os.environ.get("RADARLRP_PAPER_DIR", REPO_DIR.parent)))
OUTPUT_DIR = str(REPO_DIR / "plots" / "output")
