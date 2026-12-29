"""Compares tracking accuracy with 8 to 18 LRPs in the medium room for Part I.

The PSO run with the lowest f2 for eight LRPs supplies all placements.
For each number of LRPs, the figure uses the placement with the lowest
f2 in that run.

At each level of realism, medium_nlrps_<level>.pdf shows the tracking
error distribution (fig:cdf_medium_nlrps) and medium_nlrps_<level>_time.pdf
shows the first 30 steps of initialization (fig:time_medium_nlrps).
"""
import matplotlib.pyplot as plt

import plot_common as pc
from plot_common import Series, ORDERED, MARKERS, SOLID


SEEDS = [1, 2, 3, 4, 5]      # filter seeds
RUNS = range(1, 11)          # trajectory numbers
LEVELS = ["ideal", "free", "lab"]    # theory, no clutter, clutter

# Tracking starts at step 51 (index 50). The ECDF x-axis is in cm.
PHASES = {
    "": dict(start=50, stop=None, xlim=(-0.1, 10.1)),    # tracking
}
T_STEPS = 30                 # time steps to plot, or None for all
ECDF_YLIM = (-0.03, 1.03)
TIME_YLIM = None             # error limits in cm, or None for automatic scaling
BANDS = True                 # ECDF band spans one standard deviation across seeds
TIME_BANDS = False           # optional band across all runs and seeds
FS = 46                      # base font size
OUT = pc.PART1               # Set to None to display the figures only.

# Comment out an entry to omit its curve and rows in make_tables.py.
# PSO_eval.print_layout_objectives("medium") recomputes f1 and f2 for each layout.
C, M = ORDERED, MARKERS
#          label       folder               color   style  marker
SERIES = [
    Series("8 LRPs",   "medium_f2_opt",     C[0],   SOLID, M[0], f1=0.3175, f2=1.2174),
    Series("10 LRPs",  "medium_f2_opt_10",  C[1],   SOLID, M[1], f1=0.2533, f2=1.0975),
    Series("12 LRPs",  "medium_f2_opt_12",  C[2],   SOLID, M[2], f1=0.1818, f2=0.9988),
    Series("14 LRPs",  "medium_f2_opt_14",  C[3],   SOLID, M[3], f1=0.1562, f2=0.9241),
    Series("16 LRPs",  "medium_f2_opt_16",  C[4],   SOLID, M[4], f1=0.1399, f2=0.8730),
    Series("18 LRPs",  "medium_f2_opt_18",  C[5],   SOLID, M[5], f1=0.1250, f2=0.8225),
]


if __name__ == "__main__":
    data, stats, errors = pc.scenario(
        "medium_nlrps", SERIES, SEEDS, RUNS, LEVELS, PHASES, folder=OUT, t_steps=T_STEPS,
        ecdf_ylim=ECDF_YLIM, time_ylim=TIME_YLIM, bands=BANDS, fs=FS,
        time_bands=TIME_BANDS)
    plt.show()
