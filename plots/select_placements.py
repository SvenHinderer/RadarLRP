"""Selects LRP placements for the localization experiments in Parts I and II.

The selection uses only the optimization results. For each room, the
script compares ten PSO runs (seeds 42 to 51) and keeps the run with the
lowest f2 for the number of LRPs used in Part II (4 in the small room,
8 in the medium room and 18 in the large room).

The script updates these entries in data/lrp_placements.json.

- <room>_f1_opt and <room>_f2_opt are the two ends of the Pareto front
  for the selected run and number of LRPs.
- <room>_interpol_1 through <room>_interpol_4 are the solutions nearest
  20%, 40%, 60% and 80% of the way along that front in the small and
  medium rooms. Distance is measured from the f1 minimum after scaling
  both objectives to [0, 1].
- medium_f2_opt_<n> gives the placement with the lowest f2 for n LRPs
  in the same medium room run, for n = 10, 12, 14, 16 and 18 (Part I).

The random, reference and demonstrator placements stay unchanged.
Set save=False to preview the selection. If the placements change, copy
the printed f1 and f2 values into the corresponding plot_ecdf_*.py scripts.
"""
import json

import numpy as np

from indoor_positioning.config import PLACEMENTS_FILE
from PSO_seeds import N_LRPS, load_runs

TARGETS = (0.2, 0.4, 0.6, 0.8)      # fractions of the distance along the Pareto front
INTERPOLATED_ROOMS = ('small', 'medium')
F2_OPT_LRPS = {'medium': (10, 12, 14, 16, 18)}
DECIMALS = 8                        # decimal places for x and y in meters
WIDTH = 78                          # line width for coordinate lists in the JSON file


def selected_seed(runs, room):
    """Returns the seed with the lowest f2 for the number of LRPs used in Part II."""
    n = N_LRPS[room]
    return min(runs, key=lambda seed: runs[seed].epsilon_archive.archive[n]['val'][:, 1].min())


def front(archive, n):
    """Sorts the Pareto front for n LRPs by increasing f1.

    For k placements, the objective pairs have shape (k, 2) and the
    corresponding positions have shape (k, 4, n).
    """
    val, pos = archive[n]['val'], archive[n]['pos']
    order = np.lexsort((val[:, 1], val[:, 0]))
    val, pos = val[order], pos[order]
    assert np.all(np.diff(val[:, 1]) < 0), f'the solutions with {n} LRPs are not a front'
    return val, pos


def front_positions(val):
    """Returns the relative distance of each solution along the Pareto front.

    Both objectives are scaled to [0, 1] before computing the cumulative
    distance as a fraction of the total length. The f1 minimum is at 0
    and the f2 minimum is at 1.
    """
    scaled = (val - val.min(0)) / np.ptp(val, 0)
    steps = np.hypot(*np.diff(scaled, axis=0).T)
    return np.concatenate([[0], np.cumsum(steps)]) / steps.sum()


def interpolated(position):
    """Returns the index of the closest interior solution for each target."""
    inner = np.arange(1, len(position) - 1)
    picks = [int(inner[np.argmin(np.abs(position[inner] - t))]) for t in TARGETS]
    assert len(set(picks)) == len(picks), 'two targets have the same nearest solution'
    return picks


def entry(room, pos):
    """Converts a placement from the archive to JSON fields. All LRPs share one height."""
    return {'room': room, 'z': float(pos[2][0]),
            'x': np.round(pos[0], DECIMALS).tolist(),
            'y': np.round(pos[1], DECIMALS).tolist()}


def select(room):
    """Prints the selected placements and returns their JSON entries by name."""
    runs = load_runs(room)
    n = N_LRPS[room]
    seed = selected_seed(runs, room)
    print(f'\n{room} room, best f2 with {n} LRPs:')
    for s, run in runs.items():
        print(f"  seed {s}: {run.epsilon_archive.archive[n]['val'][:, 1].min():.4f}"
              + ('  <- selected' if s == seed else ''))

    archive = runs[seed].epsilon_archive.archive
    val, pos = front(archive, n)
    position = front_positions(val)
    names = {0: f'{room}_f1_opt', len(val) - 1: f'{room}_f2_opt'}
    if room in INTERPOLATED_ROOMS:
        names.update({k: f'{room}_interpol_{i}'
                      for i, k in enumerate(interpolated(position), 1)})
    print(f'front of seed {seed} with {n} LRPs (position 0 = f1 opt, 1 = f2 opt):')
    for k, (f1, f2) in enumerate(val):
        print(f'  {k:2d}: f1 {f1:.4f}  f2 {f2:.4f}  position {position[k]:.2f}  '
              f'{names.get(k, "")}')
    placements = {names[k]: entry(room, pos[k]) for k in sorted(names, key=names.get)}

    for m in F2_OPT_LRPS.get(room, ()):
        v, p = front(archive, m)
        placements[f'{room}_f2_opt_{m}'] = entry(room, p[-1])
        print(f'  {m} LRPs, lowest f2: f1 {v[-1, 0]:.4f}  f2 {v[-1, 1]:.4f}  {room}_f2_opt_{m}')
    return placements


def number_list(key, values):
    """Wraps a JSON list at WIDTH characters and aligns the numbers across lines."""
    head = f'    "{key}": ['
    lines, line = [], head
    for i, v in enumerate(values):
        item = json.dumps(v) + (',' if i < len(values) - 1 else ']')
        if line not in (head, ' ' * len(head)) and len(line) + 1 + len(item) > WIDTH:
            lines.append(line)
            line = ' ' * len(head)
        line += ('' if line in (head, ' ' * len(head)) else ' ') + item
    return lines + [line]


def file_text(placements):
    """Formats placements to match the layout of data/lrp_placements.json."""
    lines = ['{']
    for i, (name, p) in enumerate(placements.items()):
        lines += [f'  "{name}": {{', f'    "room": "{p["room"]}",', f'    "z": {json.dumps(p["z"])},']
        x = number_list('x', p['x'])
        lines += x[:-1] + [x[-1] + ','] + number_list('y', p['y'])
        lines.append('  }' + (',' if i < len(placements) - 1 else ''))
    return '\n'.join(lines + ['}', ''])


def write(new):
    """Preserves the order of existing placements when updating the JSON file.

    Each new placement follows the last entry with the same name prefix,
    for example small_interpol_3 after small_interpol_2.
    """
    with open(PLACEMENTS_FILE) as f:
        text = f.read()
    items = list(json.loads(text).items())
    assert file_text(dict(items)) == text, f'{PLACEMENTS_FILE} has another layout'
    for name, p in new.items():
        keys = [k for k, _ in items]
        if name in keys:
            items[keys.index(name)] = (name, p)
        else:
            stem = name.rsplit('_', 1)[0]
            items.insert(max(i for i, k in enumerate(keys) if k.startswith(stem)) + 1,
                         (name, p))
    with open(PLACEMENTS_FILE, 'w') as f:
        f.write(file_text(dict(items)))
    print(f'\nwritten: {", ".join(new)} into {PLACEMENTS_FILE}')


if __name__ == '__main__':

    rooms = ['small', 'medium', 'large']
    save = True                 # Set to False to preview the selection.

    new = {}
    for room in rooms:
        new.update(select(room))
    if save:
        write(new)
