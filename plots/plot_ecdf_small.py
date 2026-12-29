"""Compares placements of four LRPs in the small room for Part II.

For each level of realism, the script saves the error distributions
during initialization (small_<level>_init.pdf) and tracking
(small_<level>.pdf) for fig:cdf_small. The time plot (fig:time_small,
small_<level>_time.pdf) shows the first 30 steps of initialization.
"""
import matplotlib.pyplot as plt

import plot_common as pc
from plot_common import Series, F1, F2, ORDERED_B, MARKERS, OPT, RAND, DOTTED, VIOLET


SEEDS = [1, 2, 3, 4, 5]      # filter seeds
RUNS = range(1, 11)          # trajectory numbers
LEVELS = ["ideal", "free", "lab"]    # theory, no clutter, clutter

# Tracking starts at step 51 (index 50). The ECDF x-axis is in cm.
PHASES = {
    "_init": dict(start=0, stop=50, xlim=(-0.1, 10.1)),  # initialization
    "": dict(start=50, stop=None, xlim=(-0.1, 10.1)),    # tracking
}
T_STEPS = 30                 # time steps to plot, or None for all
ECDF_YLIM = (-0.03, 1.03)
TIME_YLIM = None             # error limits in cm, or None for automatic scaling
BANDS = True                 # ECDF band spans one standard deviation across seeds
TIME_BANDS = False           # optional band across all runs and seeds
TIME_LEGEND = "above"        # Keep the legend clear of the curves.
FS = 46                      # base font size
OUT = pc.PART2               # Set to None to display the figures only.

# Comment out an entry to omit its curve and row in make_tables.py.
# PSO_eval.print_layout_objectives("small") recomputes f1 and f2 for each layout.
C, M = [c for c in ORDERED_B if c != VIOLET], MARKERS  # Violet marks the rectangle.
#          label                     folder                   color   style   marker
SERIES = [
    Series("int1.1",                 "small_interpol_1",      C[0],   DOTTED, M[0], f1=0.6250, f2=1.7622),
    Series("int1.2",                 "small_interpol_2",      C[1],   DOTTED, M[1], f1=0.6260, f2=1.7564),
    Series("int1.3",                 "small_interpol_3",      C[2],   DOTTED, M[2], f1=0.6667, f2=1.7492),
    Series("int1.4",                 "small_interpol_4",      C[3],   DOTTED, M[3], f1=0.6897, f2=1.7287),
    Series(r"$f_1$ opt",             "small_f1_opt",          F1,     OPT,  f1=0.5714, f2=1.7970),
    Series(r"$f_2$ opt",             "small_f2_opt",          F2,     OPT,  f1=0.7692, f2=1.7091),
    Series(r"$f_1$ rand",            "small_f1_rand",         F1,     RAND, f1=0.6250, f2=2.4787),
    Series(r"$f_2$ rand",            "small_f2_rand",         F2,     RAND, f1=0.6452, f2=1.8537),
    Series("rect",                   "small_rect",            VIOLET, OPT,  f1=0.7692, f2=1.7057),
]


if __name__ == "__main__":
    data, stats, errors = pc.scenario(
        "small", SERIES, SEEDS, RUNS, LEVELS, PHASES, folder=OUT, t_steps=T_STEPS,
        ecdf_ylim=ECDF_YLIM, time_ylim=TIME_YLIM, bands=BANDS, fs=FS,
        time_bands=TIME_BANDS, time_legend=TIME_LEGEND)
    plt.show()
