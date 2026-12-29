"""Plots the simulated AMR trajectories in the Part II appendix (fig:trajectories).

Each path starts at a dot, with an arrow showing the initial heading.
The dotted segment shows initialization. The solid segment covers the
150 positions used to evaluate tracking accuracy.

For each room, the script reads data/waypoints/waypoints_<room>.txt
and saves trajectories_<room>.pdf.
"""
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.colors import ListedColormap

import plot_common as pc
from indoor_positioning.amcl.helpers import ROOMS as ROOM_GEOMETRY
from indoor_positioning.config import REPO_DIR


ROOMS = ['small', 'medium', 'large']
N_EVAL = 150                 # Count backwards from the end of each run.
FS = 44                      # font size
FS_LAYOUT = 60               # font size for the first layout pass
OUT = pc.PART2               # Set to None to display the figures only.


def load_waypoints(file):
    """Reads each waypoint matrix as an array with one (x, y, z) row per step."""
    with open(file) as f:
        blocks = re.findall(r'=\s*\[(.*?)\]', f.read(), flags=re.S)
    return [np.array([row.split() for row in b.split(';') if row.strip()], float)
            for b in blocks]


def plot_trajectories(room, paths):
    """Draws the paths on the room's floor plan.

    Two calls to tight_layout reproduce the axis positions in the paper.
    The first pass uses a title and larger labels. The second removes the
    title and sets the final font size. Skipping the first pass shifts the
    axes by a few points.
    """
    walls = shapely.Polygon(ROOM_GEOMETRY[room]['coords'])
    plt.rc('axes', linewidth=2)
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_title('Trajectories', fontsize=FS_LAYOUT, fontweight='normal', pad=20)
    ax.tick_params(width=2, labelsize=FS_LAYOUT)
    ax.set_xlabel('X (m)', fontsize=FS_LAYOUT)
    ax.set_ylabel('Y (m)', fontsize=FS_LAYOUT)
    ax.plot(*walls.exterior.xy, color='black', linewidth=6.)
    x1, y1 = walls.bounds[2:]
    step = 5 if max(x1, y1) > 6 else 1
    ax.set_xticks(ticks=np.arange(0, x1 + 1, step))
    ax.set_yticks(ticks=np.arange(0, y1 + 1, step))

    n = len(paths)
    colors = plt.cm.turbo(np.linspace(.05, .95, n))
    sm = plt.cm.ScalarMappable(cmap=ListedColormap(colors),
                               norm=plt.Normalize(.5, n + .5))
    cb = fig.colorbar(sm, ax=ax, fraction=.0485, pad=.1,
                      ticks=np.unique(np.linspace(1, n, min(n, 4)).round()))
    cb.set_label('Trajectory', size=FS_LAYOUT - 10, labelpad=20)
    cb.ax.tick_params(labelsize=FS_LAYOUT)

    arrow = .08 * (max(x1, y1) - .4)  # length in meters
    for path, c in zip(paths, colors):
        # Share the first tracking point so the dotted and solid lines meet.
        ax.plot(*path[:-N_EVAL + 1, :2].T, color=c, linewidth=5, zorder=2.5,
                linestyle=(0, (.01, 2)), dash_capstyle='round')
        ax.plot(*path[-N_EVAL:, :2].T, color=c, linewidth=3)
        # Estimate the initial heading from the first three steps.
        u = path[3, :2] - path[0, :2]
        ax.annotate('', path[0, :2] + arrow * u / np.hypot(*u), path[0, :2],
                    arrowprops=dict(arrowstyle='-|>,head_length=.8,head_width=.25',
                                    color='black', lw=3, mutation_scale=25), zorder=4)
        ax.scatter(*path[0, :2], color=c, s=250, edgecolors='black',
                   linewidths=2, zorder=5)
    ax.axis('equal')
    fig.tight_layout()

    ax.set_title('')
    for a in fig.axes:  # map and color bar
        a.tick_params(labelsize=FS)
        a.xaxis.label.set_size(FS)
        a.yaxis.label.set_size(FS)
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    for room in ROOMS:
        paths = load_waypoints(os.path.join(REPO_DIR, 'data', 'waypoints',
                                            f'waypoints_{room}.txt'))
        fig = plot_trajectories(room, paths)
        if OUT:
            path = pc.output_path(f'trajectories_{room}.pdf', OUT)
            fig.savefig(path)
            print(f'  saved {path}')
    plt.show()
