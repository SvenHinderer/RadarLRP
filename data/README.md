# RadarLRP dataset

RadarLRP localizes a mobile robot using a 60 GHz chirp-sequence radar and octahedral ceiling reflectors (local reference points, LRPs).
The dataset includes 20 demo recordings, simulations of 25 reflector placements in three rooms, localization results and particle swarm optimization (PSO) runs.

[Zenodo · 10.5281/zenodo.25629710](https://doi.org/10.5281/zenodo.25629710) · Code: [github.com/SvenHinderer/RadarLRP](https://github.com/SvenHinderer/RadarLRP)

## Downloads

| Archive | Contents | Size per file |
|---|---|---|
| `demo__small_lrp__4GHz.zip`, `demo__large_lrp__4GHz.zip` | 10 demo recordings and localization results per reflector size | 71–73 MB |
| `demo__*__1GHz.zip`, `demo__*__2GHz.zip` | Localization results using the first quarter (1 GHz) or half (2 GHz) of each 4 GHz chirp | 22–26 MB |
| `raytrace__demo_replica_clutter.zip`, `raytrace__demo_replica_noclutter.zip` | Simulated replicas of the small-reflector demo recordings at 1, 2 and 4 GHz, with localization results | 0.4 GB |
| `raytrace__<placement>.zip` | Baseband signals and results for 10 trajectories per [placement](#reflector-placements), with clutter (room reflections) | 0.6–2.1 GB |
| `raytrace__<placement>_noclutter.zip` | The same without clutter (small and medium rooms) | 0.5–1.0 GB |
| `pso.zip` | 30 PSO runs and three random baselines | 74 MB |
| `lrp_placements.json` | Reflector coordinates in meters (`x`, `y` and a shared `z`) for all placements, including `demo` | 8 kB |

Extract the ZIP files into a common folder (`data/` in the repository). In archive names, `__` represents `/`.

## Reproducing figures and tables

To reproduce the Part I demonstrator figure, run these commands from the repository root using Python 3.11. The download is 1.1 GB.

```bash
python -m pip install -e .
python data/download_data.py demo raytrace__demo
python plots/plot_ecdf_demo.py
```

The script saves `plots/output/demo_lab.pdf`. Close the figure windows and run `python plots/make_tables.py` for the nine table rows covering demo recordings and replicas.

For complete tables, rerun `python plots/make_tables.py` after the corresponding download.

- **Part I** — `python data/download_data.py raytrace__medium_f2_opt` (12 GB extra)
- **Both papers** — `python data/download_data.py` (44 GB total, 46 GB unpacked)

## Folder structure

Results are stored alongside each input file in a folder with the same base name, e.g., `3/` for `3.pkl` or `3.mat`.

```text
demo/small_lrp/4GHz/3.pkl                 demo recording 3, small reflectors
demo/small_lrp/4GHz/3/mcl.pkl             MCL seed 1
demo/small_lrp/4GHz/3/mcl_seed2.pkl       MCL seed 2
demo/small_lrp/4GHz/3/amr_tracking.mp4    video for seed 1
raytrace/demo_replica_clutter/4GHz/3.mat  replica of demo recording 3
raytrace/small_f1_opt/3.mat               simulated trajectory 3
pso/small.pickle                          PSO, small room, seed 42
pso/small_seed43.pickle                   PSO, small room, seed 43
```

Run the Python examples from `data/` after extracting the archive named in each section. For localization and optimization, also [install the RadarLRP package](#reproducing-figures-and-tables).

## Demo recordings

Four reflectors hang 2 m above the floor of a 3 m × 4 m lab. Their side lengths are 21.5 cm (`small_lrp`) or 34 cm (`large_lrp`).
The radar (Infineon BGT60TR13C) sits 33.6 cm above the floor and sweeps from 59 to 63 GHz every 440 µs. Sampling at 640 kHz covers 3.969 GHz of each sweep. The code subtracts 0.5 cm from the measured ranges to correct for bias.

Each demo recording lasts 18–27 s and contains one entry per GroundGazer camera frame (120 ms).
The radar is set to capture a new cube every five frames (600 ms).
Between captures, `radar_cubes` repeats the last cube, so the example below compares consecutive entries to find new measurements.

GroundGazer provides the robot’s reference position and heading.
To align the radar and camera measurements in time, the localization code pairs a new cube at frame `k` with the GroundGazer pose at frame `k + 2`.
This two-frame offset was determined empirically.

Extract `demo__small_lrp__4GHz.zip` into `data/`.
This example finds the first frame where the radar cube changes in demo recording 3. It prints the frame index, cube dimensions and reference position in cm.

```python
import pickle
import numpy as np

with open("demo/small_lrp/4GHz/3.pkl", "rb") as f:
    rec = pickle.load(f)

cubes = rec["radar_cubes"]
# Start at frame 3 because frame 2 holds the first cube.
# Skip the last two frames so that k + 2 stays within the recording.
new = [k for k in range(3, len(cubes) - 2)
       if not np.array_equal(cubes[k], cubes[k - 1])]
k = new[0]
print(k, cubes[k].shape)  # 7 (227, 256)
print(round(rec["x"][k + 2], 1), round(rec["y"][k + 2], 1))  # 244.3 73.0
```

| Field | Per entry |
|---|---|
| `radar_cubes` | One receive channel, 227 chirps × 256 samples |
| `x`, `y`, `theta` | Reference position (cm) and unwrapped heading (rad, counterclockwise from the x-axis) |
| `vx`, `vy` | Velocity (cm/s) assuming 0.12 s per frame |
| `timestamps` | ISO 8601. Use elapsed time for the seven demo recordings incorrectly dated 2026-01-19. |
| `wheel_encoders`, `steering_angles` | Cumulative left and right wheel counts and commanded steering angle in degrees |

The first two radar entries and the first six poses are `None`.
Because of mechanical issues with the robot, we simulate odometry from GroundGazer poses (`x`, `y`, `theta`) and leave `wheel_encoders` and `steering_angles` unused.

## Simulated signals

Extract `raytrace__small_f1_opt.zip` into `data/`.

```python
from scipy.io import loadmat

sim = loadmat("raytrace/small_f1_opt/3.mat", simplify_cells=True)
print(sim["data"]["cubes"].shape)  # (200, 128, 256) time steps × samples × chirps
```

| Simulation | Time between consecutive radar measurements | Samples per chirp | Chirps used for localization |
|---|---|---|---|
| Rooms (2 GHz, 200 steps) | 0.1 s | 128, 256, 512 (small, medium, large) | First 128 |
| Demonstrator replicas | 0.6 s | 64, 128, 256 (1, 2, 4 GHz) | First 227 |

In a simulated replica, step `i` corresponds to camera frame `new[i]` in the [demo recording](#demo-recordings).

- `data.pos_gt` gives the robot’s position (x, y, z) in meters. `data.vel_gt` gives its velocity (x, y) in m/s.
- `B`, `f` and `f_s` give the bandwidth, center frequency and sampling rate in Hz. `T` and `T_p` give the chirp duration and chirp repetition interval in seconds.
- `deltat` is the time between consecutive radar measurements in seconds.
- `data.r` and `data.D` contain the ground-truth range (m) and radial velocity (m/s, positive when receding) of all LRPs with an unobstructed path to the radar. When loading these values, the localization code excludes LRPs outside the radar’s main lobe.

Each row in `data.r` and `data.D` corresponds to one time step. The ray tracer skips occluded LRPs and pads each row with zeros to 100 columns. As a result, the same column can represent different LRPs at different time steps.

## Localization results

This example reuses `demo__small_lrp__4GHz.zip` from [Demo recordings](#demo-recordings).

```python
from indoor_positioning.compat import load_pickle

mcl = load_pickle("demo/small_lrp/4GHz/3/mcl.pkl",
                  main_module="indoor_positioning.amcl.kld_amcl")
error = mcl.calc_error()  # 2D error in m, from mcl.pos_estimations and mcl.pos_gt
print(round(error[30:].mean() * 100, 2))  # 0.66 cm (demo recording 3, seed 1)
```

For demo recordings, `error[i]` is the 2D position error for the radar cube at camera frame `new[i]`. For simulations, it is the error at time step `i`.

The robot can shake as it slows to a stop, so we omit the last two radar measurements with a reference pose from each demo recording. We omit the corresponding steps from the simulated replicas to compare the same part of each trajectory.

| Tracking window | Samples per trajectory |
|---|---|
| Demo recordings and replicas, `error[30:]` | 0–11. Demo recordings 5 and 8 with large reflectors end during initialization. |
| Room simulations, `error[50:]` | 150 |

For each filter seed, we pool the tracking errors across trajectories. The `*_std.tex` tables report the mean and sample standard deviation of each metric across five seeds.

We derive the robot’s speed and change in heading from GroundGazer poses or the simulated trajectory. We add Gaussian noise to both quantities to simulate odometry.

The theoretical model generates radar measurements by adding Gaussian noise to the true LRP ranges and radial velocities. Its results are stored as `mcl_ideal*.pkl` in the `_noclutter` folders for the small and medium rooms.

## Reflector placements

PSO minimizes range ambiguity (f1) and horizontal dilution of precision (f2). For each room, we compare ten runs at the listed number of LRPs and select the run with the lowest f2.

| Room | Dimensions | LRPs | Selected run |
|---|---|---|---|
| `small` | 3 × 4 × 2.5 m | 4 | `small_seed49` |
| `medium` | 10 × 10 × 4 m, L-shaped | 8 | `medium_seed51` |
| `large` | 20 × 20 × 5 m, L-shaped | 18 | `large_seed44` |

| Suffix | Selection | Paper label |
|---|---|---|
| `f1_opt`, `f2_opt` | Lowest f1 or f2 in the selected run | f1 opt, f2 opt |
| `interpol_1`–`interpol_4` | Four intermediate trade-offs (small and medium) | int1.1–int1.4 |
| `f1_rand`, `f2_rand` | Lowest f1 or f2 among 500 random placements. `large_f2_rand` also ties for the lowest f1. | f1 rand, f2 rand or rand (large room) |
| `rect` | Centered rectangle with the lowest f2 (small) | rect |
| `f2_opt_10`, `_12`, …, `_18` | Lowest f2 in `medium_seed51` for each number of LRPs | 10–18 LRPs (`medium_f2_opt` for 8) |

### Optimization runs

Extract `pso.zip` into `data/`.

```python
from indoor_positioning.placement_opt.pso import MOVNDPSO

pso = MOVNDPSO.load_pso("pso", "small_seed49")
front = pso.epsilon_archive.archive[4]  # non-dominated placements with 4 LRPs
print(front["val"].shape)  # (8, 2) f1 and f2 per placement
print(front["pos"].shape)  # (8, 4, 4) placements × rows (x, y, z in m, type) × LRPs
```

To inspect the random placements, load `small_dummy4`, `medium_dummy8` or `large_dummy18`. Each entry in `pso.particles` has `.pos` (coordinates), `.val["hamming"]` (f1) and `.val["hdop"]` (f2).

## License and citation

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite both papers by S. Hinderer and B. Yang.

- RadarLRP—Part I: Indoor Positioning with Active Radar Sensing and Passive Reflectors
- RadarLRP—Part II: Placement of Passive Reflectors with Multi-Objective Particle Swarm Optimization

[Sven Hinderer](mailto:sven.hinderer@iss.uni-stuttgart.de), Institute of Signal Processing and System Theory, University of Stuttgart
