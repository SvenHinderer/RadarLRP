"""Compares measured and simulated localization errors for Part I.

The demonstrator recordings use small or large reflectors. Truncating
the 4 GHz chirps gives the 1 and 2 GHz results. The simulations reproduce
the small-reflector recordings with and without clutter.

The script saves the tracking error distribution as demo_lab.pdf
(fig:demo_cdfs), displays the error over time and prints how much
the median error varies between recordings.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

import plot_common as pc
from plot_common import (Series, DATA_DIR, DEMO_DIR, RED, INK, BLUE, AQUA,
                         SOLID, DASHED, DOTTED)


SEEDS = [1, 2, 3, 4, 5]      # filter seeds
RUNS = range(1, 11)          # recording numbers

# Skip the first 30 steps while the filter initializes.
START_IDX = 30
STOP_IDX = None

T_STEPS = 30                 # time steps to plot, or None for all
ECDF_XLIM = (-0.2, 20.2)     # cm
ECDF_YLIM = (-0.03, 1.03)
TIME_YLIM = None             # error limits in cm, or None for automatic scaling
BANDS = 0                    # Set to 1 to show the standard deviation.
FS = 34                      # base font size
OUT = pc.PART1               # Set to None to display the figures only.
SAVE_TIME = False            # Enable to save demo_lab_time.pdf.

# Comment out entries in SETUPS or BANDWIDTHS to omit curves from the
# plot and the corresponding rows from make_tables.py.
#   label          setup folder                                         color
SETUPS = [
    ("Small",      os.path.join(DEMO_DIR, "small_lrp"),                 RED),
    ("Large",      os.path.join(DEMO_DIR, "large_lrp"),                 INK),
    ("No clutter", os.path.join(DATA_DIR, "demo_replica_noclutter"),    BLUE),
    ("Clutter",    os.path.join(DATA_DIR, "demo_replica_clutter"),      AQUA),
]
BANDWIDTHS = {
    "1GHz": SOLID,
    "2GHz": DASHED,
    "4GHz": DOTTED,
}
# All setups use the same LRP positions. The "demo" row from
# PSO_eval.print_layout_objectives("small") gives both objective values.
F1_VALUE, F2_VALUE = 0.6061, 1.7600

SERIES = [Series(f"{label}, {bw.replace('GHz', ' GHz')}", bw, color, style,
                 f1=F1_VALUE, f2=F2_VALUE, clutter=True, data_dir=folder)
          for label, folder, color in SETUPS
          for bw, style in BANDWIDTHS.items()]


def run_spread(series, data, start=0, stop=None):
    """Computes the median tracking error of each trajectory for each seed,
    averages the medians over the seeds, and reports the mean and standard
    deviation over the trajectories.
    """
    print("\nmedian error of a run (mean over seeds): mean ± std over the runs   [cm]")
    for s in series:
        if s.label not in data:
            continue
        # Some recordings end during initialization. All seeds cover the
        # same steps for a given recording, so checking one seed suffices.
        windows = [[t[start:stop] for t in trajs] for trajs in data[s.label].values()]
        used = [r for r, e in enumerate(windows[0]) if len(e)]
        medians = np.array([[np.median(runs[r]) for r in used] for runs in windows])
        per_run = medians.mean(axis=0)
        m, sd = pc.mean_std(per_run)
        steps = [len(windows[0][r]) for r in used]
        print(f"  {s.label:18s} {m:5.2f} ± {sd:4.2f}   ({len(used)} runs with "
              f"{min(steps)} … {max(steps)} time steps, {sum(steps)} in total)")


if __name__ == "__main__":
    data = pc.load(SERIES, SEEDS, RUNS)
    stats, errors = pc.print_stats(SERIES, data, START_IDX, STOP_IDX)
    run_spread(SERIES, data, START_IDX, STOP_IDX)

    fig_ecdf = pc.ecdf_figure(SERIES, data, START_IDX, STOP_IDX, xlim=ECDF_XLIM,
                              ylim=ECDF_YLIM, bands=BANDS, fs=FS, figsize=(13, 8))
    fig_time = pc.time_figure(SERIES, data, t_steps=T_STEPS, ylim=TIME_YLIM,
                              bands=BANDS, fs=FS, figsize=(13, 8))
    if OUT:
        pc.save(fig_ecdf, "demo_lab.pdf", OUT)
        if SAVE_TIME:
            pc.save(fig_time, "demo_lab_time.pdf", OUT)
    plt.show()
