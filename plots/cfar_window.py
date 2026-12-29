"""Draws the OS-CFAR window for Part I (fig:cfarwindow) in cfar_window.pdf.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from plot_common import PART1, output_path

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 13,
    "axes.titlesize": 13,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

N = 31
center = 15
guard_radius = 5
reference_radius = 15

CUT_COLOR = "#333333"
GUARD_COLOR = "#8EC5E8"
REFERENCE_COLOR = "#F4B183"
GRID_COLOR = "#263238"
BACKGROUND = "#FFFFFF"

fig, ax = plt.subplots(figsize=(4, 4))

fig.patch.set_facecolor(BACKGROUND)
ax.set_facecolor(BACKGROUND)

# Both radii are measured in bins from the central cell along each axis.
for y in range(N):
    for x in range(N):

        dx = abs(x - center)
        dy = abs(y - center)

        if dx == 0 and dy == 0:
            color = CUT_COLOR

        elif dx <= guard_radius and dy <= guard_radius:
            color = GUARD_COLOR

        elif dx <= reference_radius and dy <= reference_radius:
            color = REFERENCE_COLOR

        else:
            color = BACKGROUND

        ax.add_patch(
            Rectangle(
                (x - 0.5, y - 0.5),
                1,
                1,
                facecolor=color,
                edgecolor=GRID_COLOR,
                linewidth=0.4
            )
        )

# Draw the guard region outline along the outer edges of its cells.
ax.add_patch(
    Rectangle(
        (
            center - guard_radius - 0.5,
            center - guard_radius - 0.5
        ),
        2 * guard_radius + 1,
        2 * guard_radius + 1,
        fill=False,
        edgecolor=GRID_COLOR,
        linewidth=1.8
    )
)

# Outline the full reference window.
ax.add_patch(
    Rectangle(
        (-0.5, -0.5),
        N,
        N,
        fill=False,
        edgecolor=GRID_COLOR,
        linewidth=2.0
    )
)

ax.set_xlim(-0.5, N - 0.5)
ax.set_ylim(-0.5, N - 0.5)
ax.set_aspect("equal", adjustable="box")

ax.set_xticks(np.arange(0, N, 5))
ax.set_yticks(np.arange(0, N, 5))

ax.set_xlabel("Doppler bins", labelpad=5)
ax.set_ylabel("Range bins", labelpad=5)

ax.grid(False)

for spine in ax.spines.values():
    spine.set_color(GRID_COLOR)
    spine.set_linewidth(1.0)

ax.tick_params(
    axis="both",
    direction="out",
    length=4,
    width=0.8,
    colors=GRID_COLOR
)

plt.tight_layout()

path = output_path("cfar_window.pdf", PART1)
plt.savefig(
    path,
    bbox_inches="tight",
    facecolor="white"
)
print(f"  saved {path}")

plt.show()