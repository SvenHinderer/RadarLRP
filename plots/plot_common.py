"""Loads AMCL results and generates the localization error plots and tables.

Each run has one result file per filter seed. For example, seed 1 uses
<folder>/<run>/mcl.pkl and seed 2 uses <folder>/<run>/mcl_seed2.pkl.
The theoretical model uses the prefix mcl_ideal. Simulations without
clutter use a folder ending in _noclutter.

The cache stores 2D position errors in meters. load() converts them to cm
for all plots and tables.
"""
import os
import pickle
import re
import time
from dataclasses import dataclass

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from indoor_positioning import config
from indoor_positioning.compat import load_pickle


HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR, FALLBACK_DIR = config.PAPER_DIR, config.OUTPUT_DIR
DATA_DIR = os.path.join(config.DATA_DIR, "raytrace")
DEMO_DIR = os.path.join(config.DATA_DIR, "demo")

# Resolve classes saved under __main__ when kld_amcl.py ran as a script.
MCL_MODULE = "indoor_positioning.amcl.kld_amcl"

# Only read a result file again if its size or modification time changes.
# Delete the cache to recompute all errors.
CACHE_FILE = os.path.join(HERE, "error_cache.pkl")

# These keys also appear in figure names such as small_lab.pdf.
LEVELS = {
    "ideal": dict(clutter=None, ideal=True),     # theoretical model
    "free": dict(clutter=False, ideal=False),    # ray tracing without clutter
    "lab": dict(clutter=True, ideal=False),      # ray tracing with clutter
}

# Use the paper's directory if it exists. Otherwise save to FALLBACK_DIR.
PART1 = os.path.join(PAPER_DIR, "part1")  # localization framework
PART2 = os.path.join(PAPER_DIR, "part2")  # LRP placement

# Keep the same colors for f1 and f2 across figures.
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
RED, MAGENTA, GREEN, INK = "#ec4647", "#ee7fac", "#008a17", "#191919"
F1 = ORANGE
F2 = AQUA

# Pair each color with a distinct marker so curves stay legible in grayscale.
# Use ORDERED_B when the plot already uses the colors for f1 and f2.
ORDERED = [BLUE, ORANGE, AQUA, VIOLET, RED, INK]
ORDERED_B = [BLUE, VIOLET, RED, INK, MAGENTA, GREEN]
MARKERS = ["o", "s", "^", "D", "v", "P"]

SOLID = "-"
DASHED = (0, (5, 2))
DOTTED = (0, (1, 1.6))
OPT, RAND = SOLID, DASHED

FONT = "Times New Roman"
GRID_COLOR = "#e1e0d9"
AXIS_COLOR = "#52514e"
BAND_ALPHA = 0.18            # opacity of the shaded band around the mean

METRICS = ("mean", "median", "p95", "max")


@dataclass
class Series:
    """Data source and plotting options for one curve.

    The legend label doubles as the key for the results, so it must be
    unique within a figure. The table uses f1 and f2 as the placement's
    objective values.
    """
    label: str
    folder: str              # relative to data_dir, without the _noclutter suffix
    color: str
    style: object = SOLID
    marker: str = None
    f1: float = None
    f2: float = None
    clutter: bool = None     # None inherits the setting from load()
    data_dir: str = None     # defaults to DATA_DIR


# Loading
_cache = None
_cache_changed = False


def _read_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.isfile(CACHE_FILE):
            try:
                with open(CACHE_FILE, "rb") as f:
                    _cache = pickle.load(f)
            except Exception as err:
                print(f"  cache {CACHE_FILE} not readable ({err}), starting a new one")
    return _cache


def _write_cache():
    global _cache_changed
    if _cache_changed:
        tmp = CACHE_FILE + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(_cache, f)
        os.replace(tmp, CACHE_FILE)
        _cache_changed = False


def error_trajectory(path):
    """Returns the 2D position error in m at each time step."""
    global _cache_changed
    cache = _read_cache()
    key = os.path.abspath(path)
    stat = os.stat(path)
    signature = (stat.st_mtime_ns, stat.st_size)
    if key in cache and cache[key][0] == signature:
        return cache[key][1]

    mcl = load_pickle(path, main_module=MCL_MODULE)
    error = np.linalg.norm(np.asarray(mcl.pos_gt)[:, :2]
                           - np.asarray(mcl.pos_estimations)[:, :2], axis=1)
    cache[key] = (signature, error)
    _cache_changed = True
    return error


def result_path(series, seed, run, clutter=True, ideal=False):
    """Builds the expected file path for one run and filter seed."""
    clutter = clutter if series.clutter is None else series.clutter
    folder = series.folder + ("" if clutter else "_noclutter")
    prefix = "mcl_ideal" if ideal else "mcl"
    name = f"{prefix}.pkl" if seed == 1 else f"{prefix}_seed{seed}.pkl"
    return os.path.join(series.data_dir or DATA_DIR, folder, str(run), name)


def load(series, seeds, runs, clutter=True, ideal=False, allow_empty=False):
    """Loads each run's error trajectory in cm.

    data[label][seed] holds the trajectories in the requested run order.
    A seed contributes to a series only if all requested runs are available.
    The loader reports partial seeds and series with no complete seeds.
    It silently skips individual seeds with no files.

    If no series has a complete seed, load() exits by default. With
    allow_empty=True it returns an empty dictionary instead.

    The theoretical model can use either results folder. With clutter=None
    and no series override, the first requested seed and run determine
    which folder to use. If the file is missing from the regular folder,
    the loader uses the _noclutter folder for the whole series.
    """
    labels = [s.label for s in series]
    if len(set(labels)) != len(labels):
        raise ValueError(f"series labels have to be unique: {labels}")

    seeds, runs = list(seeds), list(runs)
    data = {}
    for s in series:
        c = clutter
        if c is None and s.clutter is None:
            c = os.path.isfile(result_path(s, seeds[0], runs[0], True, ideal))
        per_seed = {}
        for seed in seeds:
            paths = [result_path(s, seed, run, c, ideal) for run in runs]
            missing = [p for p in paths if not os.path.isfile(p)]
            if missing:
                if len(missing) < len(paths):
                    print(f"  {_plain(s.label)}, seed {seed}: {len(missing)}/{len(paths)} "
                          f"runs missing, seed left out")
                continue
            per_seed[seed] = [100 * error_trajectory(p) for p in paths]
        if per_seed:
            data[s.label] = per_seed
        else:
            first = result_path(s, seeds[0], runs[0], c, ideal)
            print(f"  {_plain(s.label)}: no complete seed (looked for "
                  f"{os.path.normpath(first)} …), left out")
    _write_cache()
    if not data and not allow_empty:
        raise SystemExit("No results found - check the folders, SEEDS and RUNS.")
    return data


# Statistics
def mean_std(x):
    """Returns the mean and sample standard deviation along the first axis.

    For a single observation, the standard deviation is set to zero.
    """
    x = np.asarray(x)
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=1) if x.shape[0] > 1 else np.zeros_like(mean)
    return mean, std


def pooled_errors(data, start=0, stop=None):
    """Joins the [start:stop] slices of all runs for each series and seed."""
    return {label: {seed: np.concatenate([t[start:stop] for t in trajs])
                    for seed, trajs in seeds.items()}
            for label, seeds in data.items()}


def error_stats(e):
    """Returns the mean, median, 95th percentile and maximum error in cm."""
    return {"mean": np.mean(e), "median": np.median(e),
            "p95": np.percentile(e, 95), "max": np.max(e)}


def statistics(data, start=0, stop=None):
    """Computes each metric per seed, then summarizes it across seeds.

    Each time step in the selected window contributes one error, so longer
    runs carry more weight. Each seed has equal weight in the final summary.
    The three returned dictionaries contain the following values.

        stats[label][metric]           Mean and sample standard deviation across seeds
        per_seed[label][seed][metric]  Metric for one seed
        errors[label][seed]            Pooled errors in cm
    """
    errors = pooled_errors(data, start, stop)
    stats, per_seed = {}, {}
    for label in data:
        per_seed[label] = {seed: error_stats(e) for seed, e in errors[label].items()}
        values = np.array([[st[k] for k in METRICS] for st in per_seed[label].values()])
        m, sd = mean_std(values)
        stats[label] = {k: (m[i], sd[i]) for i, k in enumerate(METRICS)}
    return stats, per_seed, errors


def print_stats(series, data, start=0, stop=None):
    """Prints the mean and standard deviation of each metric across seeds.

    For each seed, it also prints the mean and maximum error to help spot
    convergence problems. Returns the summary across seeds and the pooled
    errors from statistics().
    """
    stats, per_seed, errors = statistics(data, start, stop)
    shown = [s for s in series if s.label in data]
    width = max(len(_plain(s.label)) for s in shown) + 11

    window = f"time steps {start} … {'end' if stop is None else stop}"
    print(f"\nmean ± std over seeds, {window}   [cm]")
    print(f"{'':{width}s}" + "".join(f"{k:>18s}" for k in METRICS))
    for s in shown:
        n = len(data[s.label])
        name = f"{_plain(s.label)} ({n} seed{'' if n == 1 else 's'})"
        print(f"{name:{width}s}" + "".join(f"{m:>10.2f} ± {sd:5.2f}"
                                            for m, sd in stats[s.label].values()))

    print(f"\nper seed, {window}   [cm]")
    for s in shown:
        for k in ("mean", "max"):
            name = f"{_plain(s.label)}, {k}"
            print(f"{name:{width}s}" + "".join(f"  seed {seed}: {st[k]:6.2f}"
                                                for seed, st in per_seed[s.label].items()))
    return stats, errors


def _plain(label):
    """Strips math formatting from legend labels for console output."""
    return label.replace("$", "").replace("\\", "").replace("{", "").replace("}", "")


# Figures
def setup_style():
    mpl.rcParams.update({
        "font.family": FONT,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.cal": "cmsy10",
        "lines.dash_capstyle": "round",
    })


def _style_axes(ax, xlabel, ylabel, fs):
    """Draws a light grid behind the curves and keeps the left and bottom axes."""
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.set_ylabel(ylabel, fontsize=fs)
    ax.grid(True, color=GRID_COLOR, linewidth=1.2)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_COLOR)
        ax.spines[side].set_linewidth(1.2)
    ax.tick_params(axis="both", labelsize=fs - 2, color=AXIS_COLOR,
                   width=1.2, length=6)


def _add_legend(ax, loc, fs):
    """Gives the legend a white background so the text stays legible over curves.

    A Matplotlib location gives two columns inside the plot. The special
    value "above" puts the legend in three columns above the axes.
    """
    place = dict(loc=loc, ncol=2)
    if loc == "above":
        place = dict(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    legend = ax.legend(fontsize=fs - 8, **place,
                       frameon=True, framealpha=0.9, fancybox=False,
                       handlelength=2.4, labelspacing=0.3, columnspacing=1.2)
    legend.get_frame().set_edgecolor(GRID_COLOR)
    legend.get_frame().set_linewidth(1)


def _drawn(series, data):
    return [s for s in series if s.label in data]


def _marker_style(s, fs):
    """Scales the marker with the font and adds a white outline."""
    if s.marker is None:
        return {}
    return dict(marker=s.marker, markersize=0.37 * fs, markeredgecolor="white",
                markeredgewidth=1.5)


def ecdf_figure(series, data, start=0, stop=None, xlim=(-0.1, 10.1),
                ylim=(-0.03, 1.03), bands=True, fs=46, figsize=(13.5, 8)):
    """Plots the empirical cumulative distribution of localization error in cm.

    Each seed contributes one ECDF, computed from the selected time steps
    of all its runs. At each error threshold, the curve shows the mean
    fraction of samples at or below that threshold across seeds. The band
    extends one standard deviation above and below the mean.
    """
    setup_style()
    errors = pooled_errors(data, start, stop)
    x = np.linspace(*xlim, 2001)

    fig, ax = plt.subplots(figsize=figsize)
    drawn = _drawn(series, data)
    for k, s in enumerate(drawn):
        F = np.array([np.searchsorted(np.sort(e), x, side="right") / e.size
                      for e in errors[s.label].values()])
        m, sd = mean_std(F)
        if bands:
            ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1),
                            color=s.color, alpha=BAND_ALPHA, linewidth=0)
        # Stagger markers by probability so they stay apart on steep curves.
        levels = (np.arange(5) + (k + 0.5) / len(drawn)) / 5.2
        marks = sorted(set(np.searchsorted(m, levels).clip(0, x.size - 1)))
        ax.plot(x, m, label=s.label, color=s.color, linestyle=s.style,
                linewidth=3, markevery=marks, **_marker_style(s, fs))

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    _style_axes(ax, "Error (cm)", "CDF", fs)
    _add_legend(ax, "lower right", fs)
    fig.tight_layout()
    return fig


def time_figure(series, data, t_steps=30, ylim=None, bands=True, fs=46,
                figsize=(13.5, 8), legend="upper right"):
    """Plots the mean error in cm at each time step.

    Each run of each seed contributes one value per step. The optional band
    shows one standard deviation above and below the mean. Each series ends
    at its shortest run or at t_steps, whichever comes first. Set t_steps
    to None to use the full length of the shortest run.

    The papers count steps from 1, so a slice of [50:] starts at step 51.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    t_max = 0
    drawn = _drawn(series, data)
    for i, s in enumerate(drawn):
        seeds = data[s.label].values()
        T = min(len(t) for trajs in seeds for t in trajs)
        if t_steps is not None:
            T = min(T, t_steps)
        E = np.array([t[:T] for trajs in seeds for t in trajs])
        m, sd = mean_std(E)
        k = np.arange(1, T + 1)
        if bands:
            ax.fill_between(k, np.clip(m - sd, 0, None), m + sd,
                            color=s.color, alpha=BAND_ALPHA, linewidth=0)
        every = max(T // 6, 1)
        ax.plot(k, m, label=s.label, color=s.color, linestyle=s.style,
                linewidth=3,
                markevery=(i * every // max(len(drawn), 1) % every, every),
                **_marker_style(s, fs))
        t_max = max(t_max, T)

    ax.set_xlim(1, t_max)
    spacing = max(5 * round(t_max / 30), 5)
    ax.set_xticks([1] + list(range(spacing, t_max + 1, spacing)))
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(bottom=0)
    _style_axes(ax, "Time step", "Error (cm)", fs)
    _add_legend(ax, legend, fs)
    fig.tight_layout()
    return fig


# Output
def output_path(name, folder):
    """Uses FALLBACK_DIR for the output file if the requested folder is missing."""
    if not os.path.isdir(folder):
        os.makedirs(FALLBACK_DIR, exist_ok=True)
        folder = FALLBACK_DIR
    return os.path.join(folder, name)


def save(fig, name, folder):
    """Saves the figure as a PDF and prints its path."""
    path = output_path(name, folder)
    fig.savefig(path, bbox_inches="tight")
    print(f"  saved {path}")


def scenario(name, series, seeds, runs, levels, phases, folder=None, t_steps=30,
             ecdf_ylim=(-0.03, 1.03), time_ylim=None, bands=True, fs=46,
             save_time=True, time_bands=None, time_legend="upper right"):
    """Plots a scenario at each requested level of realism with available data.

    Each entry in phases defines one ECDF. Its key is the filename suffix,
    and its settings select the time slice [start:stop] and optional x-axis
    limits in cm. The time plot always starts at step 1.

    Set folder to save <name>_<level><suffix>.pdf for each ECDF and
    <name>_<level>_time.pdf for the time plot. Set save_time=False to save
    only the ECDFs. The time plot inherits bands unless time_bands is set.
    Pass "above" as time_legend to move its legend outside the axes.

    Returns the trajectories in data[level][label][seed] and the two results
    of print_stats() in stats[level + suffix] and errors[level + suffix].
    """
    data, stats, errors = {}, {}, {}
    for level in levels:
        print(f"\n=== {name}, {level} ===")
        d = load(series, seeds, runs, allow_empty=True, **LEVELS[level])
        if not d:
            continue
        data[level] = d
        for suffix, phase in phases.items():
            key = level + suffix
            stats[key], errors[key] = print_stats(series, d, phase["start"], phase["stop"])
            fig = ecdf_figure(series, d, phase["start"], phase["stop"],
                              xlim=phase.get("xlim", (-0.1, 10.1)), ylim=ecdf_ylim,
                              bands=bands, fs=fs)
            if folder:
                save(fig, f"{name}_{key}.pdf", folder)
        fig = time_figure(series, d, t_steps=t_steps, ylim=time_ylim,
                          bands=bands if time_bands is None else time_bands, fs=fs,
                          legend=time_legend)
        if folder and save_time:
            save(fig, f"{name}_{level}_time.pdf", folder)
    if not data:
        print(f"\n{name}: no results found - check the folders, SEEDS and RUNS.")
    return data, stats, errors


def _cell(mean, std, bold, with_std):
    text = f"{mean:.2f}"
    if bold:
        text = f"\\textbf{{{text}}}"
    if with_std:
        text += f" $\\pm$ {std:.2f}"
    return text


def _objective(value, bold):
    text = f"{value:.4f}"
    return f"\\textbf{{{text}}}" if bold else text


def _tex_label(label):
    """Formats quantities such as "1 GHz" as \\SI{1}{GHz} for LaTeX."""
    return re.sub(r"(\d+(?:\.\d+)?) (GHz|cm|m)\b", r"\\SI{\1}{\2}", label)


def write_table(name, folder, blocks, std=True, source=""):
    """Writes a LaTeX tabular with placement objectives and errors in cm.

    Each block is a (heading, series, stats) tuple. The series set the row
    order and supply f1 and f2. The first result of statistics() or
    print_stats() supplies stats. Series without results are omitted.

    With std=True, each mean is followed by the standard deviation across
    seeds if that deviation is positive. Within each block, the lowest
    values appear in bold unless the entire column ties.

    The table requires booktabs. Include the file with \\input{<name>}
    inside a table environment. Returns the file path or None if there are
    no rows to write.
    """
    n_cols = 3 + len(METRICS)
    head = ["", "$f_1$", "$f_2$", "Mean", "Median", "P95", "Max"]
    lines = [f"% Written by {source or 'plot_common.write_table'} on "
             f"{time.strftime('%Y-%m-%d %H:%M')}. Do not edit, run the script again.",
             f"\\begin{{tabular}}{{l {' '.join('r' * (n_cols - 1))}}}",
             "\t\\toprule",
             "\t" + " & ".join(head) + "\\\\"]
    for heading, series, stats in blocks:
        rows = [s for s in series if s.label in stats]
        if not rows:
            continue
        lines += ["\t\\midrule",
                  f"\t\\multicolumn{{{n_cols}}}{{l}}{{{heading}}} \\\\",
                  "\t\\midrule"]
        # Compare errors at the precision shown in the table so equal
        # printed values tie. Compare f1 and f2 as supplied by the series.
        best = {}
        for k in METRICS:
            shown = {f"{stats[s.label][k][0]:.2f}" for s in rows}
            best[k] = min(shown, key=float) if len(shown) > 1 else None
        for a in ("f1", "f2"):
            shown = {getattr(s, a) for s in rows}
            best[a] = min(shown) if len(shown) > 1 else None
        for s in rows:
            cells = [_tex_label(s.label)]
            cells += [_objective(getattr(s, a), getattr(s, a) == best[a])
                      for a in ("f1", "f2")]
            for k in METRICS:
                m, sd = stats[s.label][k]
                cells.append(_cell(m, sd, f"{m:.2f}" == best[k], std and sd > 0))
            lines.append("\t" + " & ".join(cells) + " \\\\")
    if len(lines) == 4:
        print(f"  no results for {name}, nothing written")
        return None
    lines += ["\t\\bottomrule", "\\end{tabular}", ""]

    path = output_path(name, folder)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  saved {path}")
    return path
