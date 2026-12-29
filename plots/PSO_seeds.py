"""Compares ten PSO runs with different seeds for Part II (fig:pso_seeds).

Each row corresponds to a number of LRPs R. Each dot represents one
run. The f1 and f2 plots show how far each run's minimum lies above the
best value in that row, as a percentage. The size plot shows how many
placements with R LRPs each run retained in its epsilon-archive.

Set room and save at the bottom of the script. The three output files
are seeds_<room>_f1.pdf, seeds_<room>_f2.pdf and seeds_<room>_size.pdf.
"""
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from indoor_positioning.amcl.helpers import create_PSO
from indoor_positioning.config import DATA_DIR
from indoor_positioning.placement_opt.pso import MOVNDPSO, PAPER_RUNS

from plot_common import AXIS_COLOR, BLUE, GRID_COLOR, INK, PART2, output_path, setup_style

PSO_DIR = os.path.join(DATA_DIR, 'pso')
SEEDS = range(42, 52)
# Number of LRPs used for localization in each room in Part II.
N_LRPS = {'small': 4, 'medium': 8, 'large': 18}
# Show all values of R if there are at most ROWS_ALL. Otherwise show
# ROWS equally spaced values starting with the smallest R.
ROWS_ALL, ROWS = 6, 4

FIGSIZE = (3.3, 2.3)
ROW_HEIGHT = 0.45           # extra height in inches for each row beyond ROWS
FS = 15
DOT = 46                    # marker area in square points
DOT_STACKED = 30            # smaller markers for stacked counts


def load_runs(room):
    """Loads the runs from data/pso and indexes them by seed.

    The seed in PAPER_RUNS uses <room>.pickle. All other runs use
    <room>_seed<s>.pickle.
    """
    paper_seed = PAPER_RUNS[room]['seed']
    return {seed: MOVNDPSO.load_pso(PSO_DIR, room if seed == paper_seed
                                    else f'{room}_seed{seed}')
            for seed in SEEDS}


def dot_plot(rows, labels, integer=False, marks=()):
    """Plots one dot per run and one row per number of LRPs.

    Identical integer values stack vertically. For continuous values, the
    number above each group of overlapping dots gives the number of runs.
    The x-axis also covers any reference values in marks.
    """
    height = FIGSIZE[1] + ROW_HEIGHT * max(len(rows) - ROWS, 0)
    fig = plt.figure(figsize=(FIGSIZE[0], height))
    left = 0.27 if any(labels) else 0.08
    bottom = 0.2 * FIGSIZE[1] / height
    ax = fig.add_axes([left, bottom, 0.92 - left, 1 - bottom - 0.24 * FIGSIZE[1] / height])

    values = np.concatenate(rows).astype(float)
    lo, hi = min([values.min(), *marks]), max([values.max(), *marks])
    pad = 0.03 * ((hi - lo) or 1.0)
    # Keep the left margin at or above zero when all values are nonnegative.
    lo, hi = (lo - pad if lo < 0 or lo - pad >= 0 else 0.0), hi + pad
    ticks = mpl.ticker.MaxNLocator(nbins=5, steps=[1, 2, 5, 10],
                                   integer=integer).tick_values(lo, hi)
    ticks = ticks[(ticks >= ticks[ticks <= lo].max()) & (ticks <= ticks[ticks >= hi].min())]
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0], ticks[-1])

    pos = ax.get_position()
    y_range = len(rows) + 0.3
    dot = DOT_STACKED if integer else DOT
    # Convert the marker diameter from points to x-axis units to detect
    # overlap. Leave a one-point gap between stacked dots.
    diameter_pt = np.sqrt(dot)
    diameter = diameter_pt / (72 * pos.width * FIGSIZE[0]) * (ticks[-1] - ticks[0])
    offset = (diameter_pt + 1) / (72 * pos.height * height / y_range)
    for y, vals in zip(range(len(rows) - 1, -1, -1), rows):
        ax.axhline(y, color=GRID_COLOR, linewidth=1, zorder=1)
        vals = np.sort(vals)
        if integer:
            for val, count in zip(*np.unique(vals, return_counts=True)):
                ax.scatter(np.full(count, val), y + offset * (np.arange(count) - (count - 1) / 2),
                           s=dot, color=BLUE, edgecolor='white', linewidth=0.6, zorder=3,
                           clip_on=False)
            continue
        groups = np.split(vals, np.flatnonzero(np.diff(vals) >= diameter) + 1)
        ax.scatter(vals, np.full(len(vals), y), s=dot, color=BLUE, alpha=0.55,
                   edgecolor='none', zorder=3, clip_on=False)
        for group in groups:
            if len(group) > 1:
                ax.text(group.mean(), y + 0.2, str(len(group)), fontsize=FS - 4,
                        color=INK, ha='center', va='bottom')

    ax.set_ylim(-0.65, y_range - 0.65)
    ax.set_yticks(range(len(rows) - 1, -1, -1), labels, fontsize=FS)
    ax.tick_params(axis='x', labelsize=FS, color=AXIS_COLOR, width=1, length=4)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.grid(axis='x', color=GRID_COLOR, linewidth=1)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(AXIS_COLOR)
    ax.spines['bottom'].set_linewidth(1)
    return fig, ax


def seed_figures(runs, room):
    """Returns the f1, f2 and archive size plots keyed by PDF filename."""
    n = N_LRPS[room]
    archives = [run.epsilon_archive.archive for run in runs.values()]
    # Only compare values of R for which every run has a solution.
    common = sorted(set.intersection(*(set(archive) for archive in archives)))
    if len(common) <= ROWS_ALL:
        rows = common
    else:
        step = (common[-1] - common[0]) // (ROWS - 1)
        rows = [common[0] + i * step for i in range(ROWS)]
    labels = [f'$R={k}$' for k in rows]
    best = {k: np.array([[archive[k]['val'][:, obj].min() for archive in archives]
                         for obj in (0, 1)]) for k in rows}
    above = {obj: [100 * (best[k][obj] / best[k][obj].min() - 1) for k in rows]
             for obj in (0, 1)}
    sizes = [np.array([len(archive[k]['val']) for archive in archives]) for k in rows]

    figures = {}
    setup_style()
    # Mark the rectangular reference on the same scale as the optimized
    # placements. Its f2 can fall below the best value found by PSO.
    marks = ()
    if room == 'small':
        rect = 100 * (create_PSO('small_rect').objectives()[1] / best[n][1].min() - 1)
        marks = (rect,)
    figures[f'seeds_{room}_f2.pdf'], ax = dot_plot(above[1], labels, marks=marks)
    for rect in marks:
        y = len(rows) - 1 - rows.index(n)
        ax.plot([rect, rect], [y - 0.45, y + 0.45], color=INK, linestyle='--',
                linewidth=2, zorder=2)
        ax.text(rect, y + 0.5, 'rect', fontsize=FS - 2, fontweight='bold', color=INK,
                ha='center', va='bottom')
    figures[f'seeds_{room}_f1.pdf'], _ = dot_plot(above[0], labels)
    figures[f'seeds_{room}_size.pdf'], _ = dot_plot(sizes, labels, integer=True)
    return figures


def print_runs(runs, room):
    """Summarizes each run and identifies the seed with the lowest f2.

    The minima of f1 and f2 refer to the number of LRPs used in Part II.
    The total number of solutions covers the entire archive.
    """
    n = N_LRPS[room]
    best_f2 = {}
    print(f'{room} room, {n} LRPs:')
    for seed, run in runs.items():
        archive = run.epsilon_archive.archive
        best_f2[seed] = archive[n]['val'][:, 1].min()
        print(f'  seed {seed}: {run.iteration:3d} iterations, best f1 = '
              f"{archive[n]['val'][:, 0].min():.4f}, best f2 = {best_f2[seed]:.4f}, "
              f"{sum(len(a['val']) for a in archive.values()):3d} solutions")
    selected = min(best_f2, key=best_f2.get)
    print(f'  lowest f2 with {n} LRPs: seed {selected}')


if __name__ == '__main__':

    room = 'small'              # 'small', 'medium' or 'large'
    save = False                # Save PDFs to part2/ or, if missing, plots/output/.

    runs = load_runs(room)
    print_runs(runs, room)
    for name, fig in seed_figures(runs, room).items():
        if save:
            path = output_path(name, PART2)
            fig.savefig(path)
            print(f'  saved {path}')

    plt.show()
