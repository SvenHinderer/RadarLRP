"""Generates the LaTeX tables of tracking errors for both papers.

Part I (tab_errors_demo.tex) shows how the number of LRPs affects the
tracking error in the medium room and compares the demonstrator with
its simulated replica. Part II (tab_errors_loc.tex) compares placements
in all three rooms.

Each row uses the placement and objective values from the corresponding
plot script. Errors are in cm. Each metric is averaged across filter
seeds. Files ending in _std.tex also report the standard deviation.

The tables use booktabs for horizontal rules and siunitx for units.
The versions without standard deviations fit one column. Use table*
for the wider versions with standard deviations. For example, the
single-column table for Part II can be included with

    \\begin{table}[h!]
        \\centering
        \\setlength{\\tabcolsep}{5pt}
        \\caption{…}
        \\label{tab:errors_loc}
        \\input{tab_errors_loc}
    \\end{table}

With pdflatex installed, PREVIEW also produces plots/output/tables.pdf.
"""
import os
import shutil
import subprocess

import plot_common as pc
from plot_ecdf_small import SERIES as SMALL
from plot_ecdf_medium import SERIES as MEDIUM
from plot_ecdf_large import SERIES as LARGE
from plot_ecdf_lrp_count import SERIES as LRP_COUNT
from plot_ecdf_demo import SERIES as DEMO


SEEDS = [1, 2, 3, 4, 5]      # filter seeds
RUNS = range(1, 11)          # trajectory numbers

# Skip initialization so the tables cover only the tracking phase.
WINDOW = (50, None)          # room simulations
WINDOW_DEMO = (30, None)     # demonstrator and its simulated replica

# Each suffix selects whether to include the standard deviation across seeds.
VARIANTS = {
    "": False,
    "_std": True,
}

# Part II uses simulations with clutter. Add "free": "_free" to also
# write tab_errors_loc_free.tex for simulations without clutter.
LEVELS = {"lab": ""}

# Part I groups the simulation results by level of realism.
LRP_COUNT_BLOCKS = {
    "ideal": r"Medium room, theoretical model (Fig.~\ref{fig:n_lrps_abstract})",
    "free": r"Medium room, simulation without clutter and $B=\SI{2}{GHz}$ "
            r"(Fig.~\ref{fig:n_lrps_freespace})",
    "lab": r"Medium room, simulation with clutter and $B=\SI{2}{GHz}$ "
           r"(Fig.~\ref{fig:n_lrps_lab})",
}

PREVIEW = True


def rows(series, labels):
    """Selects the available series in the order given by labels."""
    by_label = {s.label: s for s in series}
    return [by_label[label] for label in labels if label in by_label]


def block(heading, series, window, **load_args):
    """Builds a group of rows from its heading, placements and error statistics.

    The settings for the selected level of realism pass through to pc.load().
    """
    data = pc.load(series, SEEDS, RUNS, allow_empty=True, **load_args)
    stats = pc.statistics(data, *window)[0] if data else {}
    return heading, series, stats


def preview(paths):
    """Compiles the generated tables into one PDF, with one table per page."""
    if shutil.which("pdflatex") is None:
        print("  no preview: pdflatex was not found")
        return
    os.makedirs(pc.FALLBACK_DIR, exist_ok=True)
    lines = [r"\documentclass[10pt]{article}",
             r"\usepackage[a4paper,margin=2cm]{geometry}",
             r"\usepackage{booktabs,siunitx}",
             r"\renewcommand{\ref}[1]{X}      % the figure labels are in the papers",
             r"\begin{document}"]
    for path in paths:
        lines += [r"\begin{table}[p]", r"\centering\footnotesize\setlength{\tabcolsep}{5pt}",
                  rf"\caption{{\texttt{{\detokenize{{{path}}}}}}}",
                  rf"\input{{{path}}}", r"\end{table}", r"\clearpage"]
    lines += [r"\end{document}", ""]
    with open(os.path.join(pc.FALLBACK_DIR, "tables.tex"), "w") as f:
        f.write("\n".join(lines))
    done = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                           "tables.tex"], cwd=pc.FALLBACK_DIR, capture_output=True, text=True)
    pdf = os.path.join(pc.FALLBACK_DIR, "tables.pdf")
    if done.returncode == 0:
        for ending in (".aux", ".log"):
            os.remove(pdf[:-4] + ending)
        print(f"  saved {pdf}")
    else:
        print(f"  no preview: pdflatex failed, see {pdf[:-4]}.log")


if __name__ == "__main__":
    # Follow the Pareto front from the f1 minimum to the f2 minimum.
    FRONT = [r"$f_1$ opt", *(f"int1.{i}" for i in range(1, 5)), r"$f_2$ opt"]
    RAND = [r"$f_1$ rand", r"$f_2$ rand"]
    GHZ = ["1 GHz", "2 GHz", "4 GHz"]

    tables = []                  # Each entry holds a filename stem, folder and row groups.

    # Part II compares placements within each room.
    for level, level_ending in LEVELS.items():
        print(f"\n=== Part II table, {level} ===")
        tables.append((f"tab_errors_loc{level_ending}", pc.PART2, [
            block(r"Small room, 4 LRPs (Fig.~\ref{fig:small_clutter_tracking})",
                  rows(SMALL, FRONT + ["rect"] + RAND), WINDOW, **pc.LEVELS[level]),
            block(r"Medium room, 8 LRPs (Fig.~\ref{fig:medium_objectives_lab})",
                  rows(MEDIUM, FRONT + RAND), WINDOW, **pc.LEVELS[level]),
            block(r"Large room, 18 LRPs",
                  rows(LARGE, FRONT + ["rand"]), WINDOW, **pc.LEVELS[level]),
        ]))

    # Part I shows the effect of the number of LRPs before the demonstrator results.
    print("\n=== Part I table ===")
    tables.append(("tab_errors_demo", pc.PART1, [
        *(block(heading, LRP_COUNT, WINDOW, **pc.LEVELS[level])
          for level, heading in LRP_COUNT_BLOCKS.items()),
        block(r"Small room, demonstrator with small and large reflectors "
              r"(Fig.~\ref{fig:demo_cdfs})",
              rows(DEMO, [f"{size}, {b}" for size in ("Small", "Large") for b in GHZ]),
              WINDOW_DEMO, clutter=True),
        block(r"Small room, simulated reproduction (Fig.~\ref{fig:demo_cdfs})",
              rows(DEMO, [f"Clutter, {b}" for b in GHZ]),
              WINDOW_DEMO, clutter=True),
    ]))

    print()
    written = []
    for ending, std in VARIANTS.items():
        for name, folder, blocks in tables:
            written.append(pc.write_table(f"{name}{ending}.tex", folder, blocks,
                                          std=std, source="make_tables.py"))

    written = [path for path in written if path]
    if PREVIEW and written:
        preview(written)
