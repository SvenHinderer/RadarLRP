"""Plots the epsilon-archives and placement maps for Part II.

For the selected room, the script uses the same PSO run as
select_placements.py and compares its best placements with the best
of 500 random placements for each objective.

High values on the f1 map indicate locations with similar radar
fingerprints elsewhere in the room. The f2 map shows horizontal dilution
of precision (HDOP). For each placement, the script prints the 95th
percentile of the f1 map and the mean of the f2 map inside the room.

Set room and the save options at the bottom of the script. save_archive
writes earchive_<room>.pdf and a second view for the large room
(fig:pso_fronts). save_maps writes the f1 and f2 maps as pso_<room>_*.pdf
for the small and medium rooms (fig:pso_small and fig:pso_medium).
"""
import os
import shutil
import subprocess
import tempfile
from copy import copy

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d import proj3d

from indoor_positioning.amcl.helpers import LAYOUTS, create_PSO
from indoor_positioning.config import DATA_DIR
from indoor_positioning.placement_opt.pso import MOVNDPSO

from plot_common import PART2, output_path
from PSO_seeds import load_runs
from select_placements import selected_seed

PSO_DIR = os.path.join(DATA_DIR, 'pso')

# Tick limits and spacing for the f1 and f2 axes of the epsilon-archive.
ARCHIVE_TICKS = {
    'small':  dict(min_hamming=0., max_hamming=.8, hamming_step=.1,
                   min_hdop=0.8, max_hdop=2.0, hdop_step=.4),
    'medium': dict(min_hamming=0.05, max_hamming=.35, hamming_step=.05,
                   min_hdop=0.8, max_hdop=1.6, hdop_step=.2),
    'large':  dict(min_hamming=0., max_hamming=.5, hamming_step=.1,
                   min_hdop=0.8, max_hdop=1.6, hdop_step=.4),
}
# In the large room, solutions with many LRPs overlap in this view.
# The inset shows the four largest values of R (number of LRPs). A second view shows
# the whole archive from another angle.
ZOOM_LRPS = 4
ZOOM_BOX = (0.58, 0.42, 0.33, 0.46)     # left, bottom, width, height as fractions
SECOND_VIEW = (20, 125)                 # elevation and azimuth in degrees
FRAME = '#0000b0'
ZLABEL_PAD = 12             # gap between the z-axis label and tick labels in points

# Each <room>_dummy<n>.pickle contains the random baseline for n LRPs.
BASELINE = {'small': 4, 'medium': 8, 'large': 18}

# If a placement has no matching color scale, use the scale for the
# closest number of LRPs in the same room.
MAP_RANGES = {
    'small':  {4:  dict(f1=(0.2, 0.8), f2=(1.3, 2.3)),
               9:  dict(f1=(0.1, 0.3), f2=(0.7, 1.3))},
    'medium': {8:  dict(f1=(0.1, 0.3), f2=(0.5, 3.0)),
               18: dict(f1=(0.05, 0.15), f2=(0.5, 1.5))},
    'large':  {18: dict(f1=(0.05, 0.25), f2=(0.5, 2.5))},
}
MAP_TICKS = {'small': (np.arange(0, 4, 1), np.arange(0, 5, 1)),
             'medium': (np.arange(0, 11, 5), np.arange(0, 11, 5)),
             'large': (np.arange(0, 21, 5), np.arange(0, 21, 5))}


def plot_archive(pso, room):
    """Plots the run's epsilon-archive with the axis limits used in Part II."""
    fig, ax = pso.plot_epsilon_archive(**ARCHIVE_TICKS[room])
    ax.zaxis.labelpad = ZLABEL_PAD
    if room == 'large':
        ax.set_zticks(np.arange(12, 32+1, 4))
    return fig, ax


def add_zoom(fig, ax, pso):
    """Adds an inset for the solutions with the most LRPs.

    Lines connect the inset to the corresponding region in the main plot.
    """
    archive = pso.epsilon_archive.archive
    levels = sorted(archive)[-ZOOM_LRPS:]
    vals = np.vstack([np.c_[archive[n]['val'], np.full(len(archive[n]['val']), n)]
                      for n in levels])
    all_vals = np.vstack([archive[n]['val'] for n in archive])
    best = {tuple(all_vals[np.argmin(all_vals[:, 0])]): 'green',
            tuple(all_vals[np.argmin(all_vals[:, 1])]): 'red'}
    colors = [best.get(tuple(v[:2]), 'black') for v in vals]

    # Project the 3D points onto the page so the box and inset line up
    # with the current viewing angle.
    fig.canvas.draw()
    x2, y2, _ = proj3d.proj_transform(vals[:, 0], vals[:, 1], vals[:, 2], ax.get_proj())
    xy = fig.transFigure.inverted().transform(ax.transData.transform(np.c_[x2, y2]))
    pad = 0.012
    x0, y0 = xy.min(axis=0) - pad
    x1, y1 = xy.max(axis=0) + pad

    left, bottom, width, height = ZOOM_BOX
    scale = min(width / (x1 - x0), height / (y1 - y0))     # Preserve the aspect ratio.
    width, height = scale * (x1 - x0), scale * (y1 - y0)
    zoom = fig.add_axes([left, bottom, width, height])
    zoom.set_xlim(x0, x1)
    zoom.set_ylim(y0, y1)
    zoom.set_xticks([])
    zoom.set_yticks([])
    zoom.patch.set_alpha(0.9)
    for spine in zoom.spines.values():
        spine.set_edgecolor(FRAME)
        spine.set_linewidth(1.5)
    order = np.argsort([c != 'black' for c in colors])  # Draw the minima last.
    zoom.scatter(xy[order, 0], xy[order, 1], s=60, c=[colors[i] for i in order],
                 marker='o', zorder=3)

    fig.add_artist(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=FRAME,
                             linewidth=1.5, transform=fig.transFigure))
    for (xa, ya), (xb, yb) in (((x1, y1), (left, bottom + height)),
                               ((x1, y0), (left, bottom))):
        fig.add_artist(Line2D([xa, xb], [ya, yb], color=FRAME, linewidth=1.2,
                              alpha=0.6, transform=fig.transFigure))
    return zoom


def archive_figures(pso, room):
    """Returns the archive views for this room keyed by PDF filename."""
    figures = {}
    fig, ax = plot_archive(pso, room)
    ax.set_box_aspect(None, zoom=0.85)      # Leave space for the axis labels.
    if room == 'large':
        add_zoom(fig, ax, pso)
    figures[f'earchive_{room}.pdf'] = fig
    if room == 'large':
        fig2, ax2 = plot_archive(pso, room)
        ax2.set_box_aspect(None, zoom=0.85)
        ax2.view_init(elev=SECOND_VIEW[0], azim=SECOND_VIEW[1])
        figures['earchive_large2.pdf'] = fig2
    return figures


def save_archive_figure(fig, name):
    """Saves the archive plot with all three axis labels.

    Matplotlib leaves extra space around 3D axes even with a tight bounding
    box. When available, pdfcrop trims those margins.
    """
    labels = [axis.label for ax in fig.axes if hasattr(ax, 'zaxis')
              for axis in (ax.xaxis, ax.yaxis, ax.zaxis)]
    path = output_path(name, PART2)
    if shutil.which('pdfcrop') is None:
        fig.savefig(path, bbox_inches='tight', pad_inches=0.02, bbox_extra_artists=labels)
        print(f'  saved {path} (not cropped: pdfcrop not found)')
        return
    with tempfile.TemporaryDirectory() as tmp:
        uncropped = os.path.join(tmp, name)
        fig.savefig(uncropped, bbox_inches='tight', pad_inches=0.02,
                    bbox_extra_artists=labels)
        subprocess.run(['pdfcrop', uncropped, path], check=True,
                       stdout=subprocess.DEVNULL)
    print(f'  saved {path}')


def print_archive(pso):
    """Prints the solutions with the lowest f1 and f2 for each number of LRPs."""
    archive = pso.epsilon_archive.archive
    for n in sorted(archive):
        vals = archive[n]['val']
        i1, i2 = np.argmin(vals[:, 0]), np.argmin(vals[:, 1])
        print(f'{n:2d} LRPs: {len(vals):3d} solutions | best f1: '
              f'({vals[i1, 0]:.4f}, {vals[i1, 1]:.4f}) | best f2: '
              f'({vals[i2, 0]:.4f}, {vals[i2, 1]:.4f})')


def best_placement(pso, n_lrps, objective):
    """Returns a particle with the best placement for a given number of LRPs.

    Objective 0 selects the lowest f1 and objective 1 the lowest f2.
    Assigning the positions to a copy leaves the saved run unchanged.
    """
    solutions = pso.epsilon_archive.archive[n_lrps]
    best_idx = np.argmin(solutions['val'][:, objective])
    particle = copy(pso.particles[0])
    particle.pos = solutions['pos'][best_idx]
    return particle


def plot_maps(particle, room):
    """Plots the f1 and f2 maps with the LRP positions overlaid."""
    n_lrps = particle.pos.shape[1]
    ranges = MAP_RANGES[room][min(MAP_RANGES[room], key=lambda n: abs(n - n_lrps))]
    xticks, yticks = MAP_TICKS[room]

    particle.plot_hamming(min_val=ranges['f1'][0], max_val=ranges['f1'][1],
                          tick_step=5, cbarsteps=5)
    plt.title(r'$f_{1}$', fontsize=60, pad=35)
    fig1 = plt.gcf()
    particle.plot_hdop(min_val=ranges['f2'][0], max_val=ranges['f2'][1],
                       tick_step=5, cbarsteps=5)
    plt.title(r'$\mathit{f}_{2}$', fontsize=60, pad=35)
    fig2 = plt.gcf()
    for fig in (fig1, fig2):
        fig.axes[-1].set_ylabel('')
        # Fit the axes to the room while keeping the same scale in x and y.
        fig.axes[0].set_xlim(xticks[0], xticks[-1])
        fig.axes[0].set_ylim(yticks[0], yticks[-1])
        fig.axes[0].set_aspect('equal', adjustable='box')
        fig.axes[0].set_xticks(xticks)
        fig.axes[0].set_yticks(yticks)
    return fig1, fig2


def print_layout_objectives(room):
    """Recomputes f1 and f2 from the coordinates in data/lrp_placements.json.

    To check all values in plot_ecdf_*.py without generating figures,
    run the following in a Python console from the plots directory.

        from PSO_eval import print_layout_objectives

        for room in ("small", "medium", "large"):
            print_layout_objectives(room)
    """
    for layout in LAYOUTS:
        if LAYOUTS[layout]['room'] == room:
            f1, f2 = create_PSO(layout).objectives()
            print(f"{layout:20s} {len(LAYOUTS[layout]['x']):2d} LRPs: "
                  f"f1 = {f1:.4f}, f2 = {f2:.4f}")


if __name__ == '__main__':

    room = 'small'              # 'small', 'medium' or 'large'
    save_archive = False        # Save to part2/ or fall back to plots/output/.
    save_maps = False           # Save the maps for the small and medium rooms.
    layouts = []                # Extra layouts to display, e.g. ['large_f2_rand'].

    runs = load_runs(room)
    seed = selected_seed(runs, room)
    pso = runs[seed]
    print(f'{room} room, run with seed {seed}, non-dominated solutions of the PSO:')
    print_archive(pso)
    for name, fig in archive_figures(pso, room).items():
        if save_archive:
            save_archive_figure(fig, name)

    # In the small and medium room filenames, min denotes the lower
    # number of LRPs in MAP_RANGES and max denotes the higher number.
    maps = {}
    for n_lrps, number in zip(MAP_RANGES[room], ('min', 'max')):
        for objective in (0, 1):
            fig1, fig2 = plot_maps(best_placement(pso, n_lrps, objective), room)
            maps[f'pso_{room}_{number}_f{objective + 1}_f1.pdf'] = fig1
            maps[f'pso_{room}_{number}_f{objective + 1}_f2.pdf'] = fig2

    baseline = MOVNDPSO.load_pso(PSO_DIR, f'{room}_dummy{BASELINE[room]}')
    print(f'\n{room} room, non-dominated random placements:')
    print_archive(baseline)
    for objective in (0, 1):
        figs = plot_maps(best_placement(baseline, BASELINE[room], objective), room)
        # Keep the f1 map of the random placement with the lowest f1 and
        # the f2 map of the one with the lowest f2.
        maps[f'pso_{room}_f{objective + 1}_rand.pdf'] = figs[objective]
    if room == 'small':  # The rectangular reference comes from a grid search.
        maps['pso_small_rect_f1.pdf'], maps['pso_small_rect_f2.pdf'] = \
            plot_maps(create_PSO('small_rect'), room)

    if save_maps and room != 'large':  # Part II omits maps for the large room.
        for name, fig in maps.items():
            path = output_path(name, PART2)
            fig.savefig(path, bbox_inches='tight', pad_inches=0.02)
            print(f'  saved {path}')

    print(f'\n{room} room, placements of the localization experiments:')
    print_layout_objectives(room)
    for layout in layouts:
        plot_maps(create_PSO(layout), room)

    plt.show()
