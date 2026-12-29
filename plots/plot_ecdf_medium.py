"""Compares placements of eight LRPs in the medium room for Part II.

For each level of realism, the script saves the tracking error
distribution as medium_<level>.pdf (fig:cdf_medium). It also displays
the error during initialization. Set SAVE_TIME to True to save that
plot as medium_<level>_time.pdf.
"""
import matplotlib.pyplot as plt

import plot_common as pc
from plot_common import Series, F1, F2, ORDERED_B, MARKERS, OPT, RAND, DOTTED


SEEDS = [1, 2, 3, 4, 5]      # filter seeds
RUNS = range(1, 11)          # trajectory numbers
LEVELS = ["ideal", "free", "lab"]    # theory, no clutter, clutter

# Tracking starts at step 51 (index 50). The ECDF x-axis is in cm.
PHASES = {
    "": dict(start=50, stop=None, xlim=(-0.1, 10.1)),    # tracking
}
T_STEPS = 50                 # time steps to plot, or None for all
ECDF_YLIM = (-0.03, 1.03)
TIME_YLIM = None             # error limits in cm, or None for automatic scaling
BANDS = True                 # Shade one standard deviation around each mean curve.
FS = 46                      # base font size
OUT = pc.PART2               # Set to None to display the figures only.
SAVE_TIME = False

# Comment out an entry to omit its curve and row in make_tables.py.
# PSO_eval.print_layout_objectives("medium") recomputes f1 and f2 for each layout.
C, M = ORDERED_B, MARKERS
#          label           folder               color   style   marker
SERIES = [
    Series(r"$f_1$ opt",   "medium_f1_opt",     F1,     OPT,          f1=0.2410, f2=1.5732),
    Series(r"$f_2$ opt",   "medium_f2_opt",     F2,     OPT,          f1=0.3175, f2=1.2174),
    Series(r"$f_1$ rand",  "medium_f1_rand",    F1,     RAND,         f1=0.2597, f2=1.6220),
    Series(r"$f_2$ rand",  "medium_f2_rand",    F2,     RAND,         f1=0.2703, f2=1.3677),
    Series("int1.1",       "medium_interpol_1", C[0],   DOTTED, M[0], f1=0.2469, f2=1.4675),
    Series("int1.2",       "medium_interpol_2", C[1],   DOTTED, M[1], f1=0.2564, f2=1.3313),
    Series("int1.3",       "medium_interpol_3", C[2],   DOTTED, M[2], f1=0.2703, f2=1.2691),
    Series("int1.4",       "medium_interpol_4", C[3],   DOTTED, M[3], f1=0.2901, f2=1.2228),
]


if __name__ == "__main__":
    data, stats, errors = pc.scenario(
        "medium", SERIES, SEEDS, RUNS, LEVELS, PHASES, folder=OUT, t_steps=T_STEPS,
        ecdf_ylim=ECDF_YLIM, time_ylim=TIME_YLIM, bands=BANDS, fs=FS,
        save_time=SAVE_TIME)
    plt.show()
