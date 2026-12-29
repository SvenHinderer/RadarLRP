# RadarLRP

RadarLRP localizes a mobile robot with a single-channel chirp-sequence radar and passive ceiling reflectors called local reference points (LRPs).
Part I describes the localization method. Part II uses multi-objective particle swarm optimization (PSO) to place the reflectors.

## Installation

RadarLRP requires **Python 3.11** and was tested on Linux. Run all shell commands from the repository root, which contains `pyproject.toml`.

```bash
conda create --name radarlrp python=3.11
conda activate radarlrp
python -m pip install -e .
```

The editable installation uses the package versions in [requirements.txt](requirements.txt).

## Reproduce the Part I demo figure

The figure compares tracking errors from demo recordings and simulated replicas. You can plot the saved results (1.1 GB) without MATLAB or radar hardware.

```bash
python data/download_data.py demo raytrace__demo
python plots/plot_ecdf_demo.py
```

The script saves `plots/output/demo_lab.pdf` and displays both the error distribution and the error over time. In the terminal, the `Small, 4 GHz` row should show a mean tracking error of **1.31 ± 0.35 cm** across five filter seeds. Close the figure windows to finish.

## Folder structure

```text
src/indoor_positioning/
    radar/              Range-Doppler processing and CFAR detection
    amcl/               Monte Carlo localization with KLD sampling
    placement_sim/      Visibility, radar fingerprints and objectives f1 and f2
    placement_opt/      PSO and Slurm scripts
    config.py           Data and output paths
raytracer/              MATLAB simulations and room models
plots/                  Figure and table scripts
    output/             Generated figures and tables
data/
    download_data.py     Downloads and extracts the Zenodo archives
    lrp_placements.json  Reflector coordinates shared by Python and MATLAB
    pattern/             Antenna and reflector patterns
    waypoints/           Robot trajectories
    demo/                Demo recordings and localization results
    raytrace/            Simulated signals and localization results
    pso/                 Saved optimization runs and random placements
```

## Downloads

Run `python data/download_data.py --list` to see the [Zenodo archives](https://doi.org/10.5281/zenodo.25629710) and their sizes. Select archives by filename prefix, as in the [demo example](#reproduce-the-part-i-demo-figure). Without arguments, the script downloads **44 GB** (46 GB unpacked).

Python stores `demo/`, `raytrace/` and `pso/` under `data/` by default. To change their location, set `RADARLRP_DATA` for both downloads and analysis. Python still reads `data/lrp_placements.json` from the repository. MATLAB always uses the repository’s `data/` folder.

The downloader skips existing folders and deletes ZIP files after extraction.

- `--force` overwrites matching files in existing folders.
- `--keep` retains the ZIP file. Selecting that archive again overwrites matching files.

See the [dataset README](data/README.md) for file formats and Python examples.

## Tables

Generate the tracking error tables from the results you downloaded.

```bash
python plots/make_tables.py
```

| Available data | Part I rows | Part II rows |
|---|---|---|
| Demo recordings and replicas only | 9 | — |
| Demo recordings and replicas plus `raytrace__medium_f2_opt` (12 GB extra) | 27 | 1 |
| All archives | 27 | 20 |

The script saves the available tables in `plots/output/` (`tab_errors_demo.tex` for Part I and `tab_errors_loc.tex` for Part II). The `*_std.tex` versions also show the sample standard deviation across filter seeds. With [pdflatex and the required packages](#optional-software) installed, the script generates a preview in `tables.pdf`.

With a partial download, expect `no complete seed` messages. The script skips a row if no filter seed has results for all ten trajectories.

## Figures

Use the listed prefixes to download the data for each script. For example, run `python plots/plot_ecdf_small.py` after downloading `raytrace__small`.

| Script in `plots/` | Figure | Download prefix | Paper |
|---|---|---|---|
| `plot_ecdf_demo.py` | Demo recordings and simulated replicas | `demo raytrace__demo` | I |
| `plot_ecdf_lrp_count.py` | Tracking accuracy with 8 to 18 LRPs | `raytrace__medium_f2_opt` | I |
| `cfar_window.py` | OS-CFAR reference window | None | I |
| `plot_ecdf_small.py` | Localization errors by placement | `raytrace__small` | II |
| `plot_ecdf_medium.py` | Localization errors by placement | `raytrace__medium` | II |
| `plot_ecdf_large.py` | Localization errors by placement | `raytrace__large` | II |
| `PSO_eval.py` | Epsilon-archives and maps of f1 and f2 | `pso` | II |
| `PSO_seeds.py` | Variation across ten PSO runs per room | `pso` | II |
| `plot_pso_illustrations.py` | Velocity update and boundary conditions for new random placements | None | II |
| `plot_trajectories.py` | Simulated robot trajectories | None | II |

Plot filenames for room simulations identify the room and the level of realism. For example, `small_lab.pdf` shows results for the small room with clutter. The three levels are `ideal` (the theoretical model), `free` (ray tracing without clutter) and `lab` (ray tracing with clutter).

Four scripts display figures without saving them by default. To save PDFs, adjust the following settings.

- `plot_ecdf_large.py` — Set `OUT = pc.PART2`.
- `PSO_eval.py` — Set `save_archive = True` for the epsilon-archive and `save_maps = True` for the f1 and f2 maps. The script saves maps only for the small and medium rooms.
- `PSO_seeds.py` and `plot_pso_illustrations.py` — Set `save = True`.

Near the end of each PSO script, set `room` to `'small'`, `'medium'` or `'large'`.

See [step 3](#3-simulate-radar-signals) for the ray tracer scene and [step 4](#4-localize-the-robot) for the localization frames.

## Recompute the results

To simulate signals for the published placements, start at [step 3](#3-simulate-radar-signals). To localize the robot using downloaded data, start at [step 4](#4-localize-the-robot).

### 1. Optimize placements

PSO minimizes range ambiguity (f1) and horizontal dilution of precision (f2). Part II uses ten runs per room (`small`, `medium`, `large`), one for each seed from 42 to 51.

```bash
python src/indoor_positioning/placement_opt/pso.py medium            # Seed 42
python src/indoor_positioning/placement_opt/pso.py medium --seed 43
```

The optimizer saves each iteration in `data/pso/` (`medium.pickle` for seed 42, `medium_seed43.pickle` for seed 43). Repeat the command to resume an interrupted run. Downloaded runs are already complete. To start over, move the corresponding file aside.

Each run took 5–9 hours (small), 15–23 hours (medium) or 5–6 days (large). Results may vary across machines and package versions.

To reproduce the random baselines in Part II, use the saved placements in `data/pso/*_dummy*.pickle`.

For **Slurm**, adapt the resources and environment in `src/indoor_positioning/placement_opt/pso_<room>.sh` to your cluster. This example submits all ten runs for the medium room.

```bash
bash src/indoor_positioning/placement_opt/pso_submit.sh medium
```

Our runs for the large room exceeded the 96-hour limit in `pso_large.sh`. If a job reaches its time limit, rerun `pso_submit.sh` for the same room. The script skips queued and running jobs. Interrupted runs resume from the last saved iteration.

### 2. Select placements

Use all 30 runs from step 1 or [download](#downloads) the `pso` archive. For each room, the script selects the run with the lowest f2 for the number of LRPs used in Part II.

**This command updates `data/lrp_placements.json`.** To preview the selection, set `save = False` in the script first.

```bash
python plots/select_placements.py
```

With the archived runs, the selected seeds are 49 (small, 4 LRPs), 51 (medium, 8 LRPs) and 44 (large, 18 LRPs).

The script leaves the random placements, `demo` and `small_rect` unchanged. The 1.96 m × 1.32 m rectangle `small_rect` has the lowest f2 among feasible centered rectangles on a 1 cm grid.

If a placement changes, move its previous simulation results out of `data/raytrace/` before steps 3 and 4. Include the `_noclutter` folder if it exists. Copy the printed f1 and f2 values into the corresponding `plots/plot_ecdf_*.py` scripts.

### 3. Simulate radar signals

Ray tracing requires [MATLAB and its toolboxes](#optional-software) and a display for Site Viewer.

Each script simulates ten trajectories and saves two `.mat` files per trajectory, one with clutter and one without. If either file is missing or unreadable, the ray tracer regenerates both files.

**Rerunning the simulations for the large room overwrites the downloaded signals** because the dataset includes only the version with clutter.

```bash
bash raytracer/run_list.sh main_small_f1_opt main_small_f2_opt
```

For longer lists, copy names from [all_scripts.txt](raytracer/all_scripts.txt) into `my_list.txt` and run `bash raytracer/run_list.sh my_list.txt`. To run a script directly in MATLAB, set the current folder to `raytracer/`.

| MATLAB script | Output under `data/raytrace/` |
|---|---|
| `main_<placement>.m` | `<placement>/` and `<placement>_noclutter/` |
| `main_demof1_<B>GHz.m` | `demo_replica_clutter/<B>GHz/` and `demo_replica_noclutter/<B>GHz/` |

Use placement names from `data/lrp_placements.json`. For the demo replicas, choose 1, 2 or 4 GHz. Simulating the small room takes about 30 minutes per trajectory (five hours per placement).

For the Part I scene, run `plot_raytracer.m`. It saves `raytracer.pdf` in the paper’s `part1/` folder if that folder exists. Otherwise, it saves the file in `plots/output/`.

### 4. Localize the robot

#### Demo recording

The [demo download](#reproduce-the-part-i-demo-figure) includes results, so the filter skips those recordings by default. This example reruns recording 3 with seed 1 in a temporary folder.

```bash
demo_dir=$(mktemp -d)
mkdir -p "$demo_dir/demo/small_lrp/4GHz"
cp "${RADARLRP_DATA:-data}/demo/small_lrp/4GHz/3.pkl" "$demo_dir/demo/small_lrp/4GHz/"
RADARLRP_DATA="$demo_dir" python src/indoor_positioning/amcl/kld_amcl.py \
    --environment demo --subfolders small_lrp/4GHz --runs 3 --seeds 1
echo "$demo_dir/demo/small_lrp/4GHz/3/"
```

Expect a mean tracking error of **0.66 cm** (printed as `0.007 m`). The last line prints the path to the results folder. For frames and videos, add `--plot 1` to the Python command before running the example. Videos require `ffmpeg`.

You may see `invalid value encountered in divide` when the filter normalizes zero vectors for hidden LRPs. The filter excludes those LRPs when matching detections.

The filter uses the first quarter of each recorded 4 GHz chirp for 1 GHz and the first half for 2 GHz.

#### Room simulations

Simulate `medium_f2_opt` in step 3 or download the archives with the prefix `raytrace__medium_f2_opt`. Both commands below skip existing results. Add `--skip_existing 0` to **overwrite them**.

```bash
python src/indoor_positioning/amcl/kld_amcl.py \
    --subfolders medium_f2_opt medium_f2_opt_noclutter --seeds 1 2 3 4 5
python src/indoor_positioning/amcl/kld_amcl.py \
    --subfolders medium_f2_opt_noclutter --meas_model theoretical --seeds 1 2 3 4 5
```

#### Filter options and output

Processing one simulated trajectory in the small room takes about three minutes per seed.

| Option | Meaning | Default |
|---|---|---|
| `--environment` | `raytrace` for simulations or `demo` for demo recordings | `raytrace` |
| `--subfolders` | Paths relative to `data/raytrace/` or `data/demo/` | `small_f1_rand_noclutter` |
| `--meas_model` | `radar` for radar processing or `theoretical` for noisy ground truth | `radar` |
| `--runs` | Recording or trajectory numbers | 1 to 10 |
| `--seeds` | Filter seeds. Both papers use 1 to 5. | 1 |
| `--plot` | 1 saves frames and videos. Use one seed at a time because seeds share filenames. | 0 |
| `--skip_existing` | 0 overwrites existing results | 1 |

For recording or trajectory `n`, the filter saves results in `<subfolder>/<n>/`. The filename is `mcl.pkl` for seed 1 and `mcl_seed<s>.pkl` for each subsequent seed `s`. The theoretical model uses the prefix `mcl_ideal`. With `--plot 1`, radar processing also saves range-Doppler maps, CFAR detections and particle plots there.

## Optional software

| Task | Requirements |
|---|---|
| Record new radar data | Infineon Radar SDK 3.5.0 from the [Radar Development Kit](https://softwaretools.infineon.com/tools/com.ifx.tb.tool.ifxradarsdk). Install the `ifxradarsdk` wheel from `python_wheels/`. |
| Ray tracing | MATLAB (tested with R2023b), Antenna Toolbox, Phased Array System Toolbox and Navigation Toolbox |
| Localization videos | `ffmpeg` |
| Figure fonts | Times New Roman (`sudo apt install ttf-mscorefonts-installer` on Ubuntu) |
| Table preview | `pdflatex` with `booktabs`, `siunitx` and `geometry` |
| Cropping archive plots | `pdfcrop` from TeX Live |
| Spyder | `python -m pip install spyder==5.4.0 "PyQt5==5.15.11" "setuptools<81"` |

## Citation

If you use this code, please cite both papers by S. Hinderer and B. Yang.

- RadarLRP—Part I: Indoor Positioning with Active Radar Sensing and Passive Reflectors
- RadarLRP—Part II: Placement of Passive Reflectors with Multi-Objective Particle Swarm Optimization

## Use of AI tools

We used ChatGPT (OpenAI) and Claude (Anthropic) to test ideas in code, to extend, review, clean up and document the code in this repository, and to prepare the data for publication.

## License

The code is available under the [MIT License](LICENSE).
Parts of `src/indoor_positioning/radar/radar.py` are based on the example code of the Infineon Radar SDK (BSD 3-Clause, see [LICENSE-Infineon](LICENSE-Infineon)).

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Contact

[Sven Hinderer](mailto:sven.hinderer@iss.uni-stuttgart.de), Institute of Signal Processing and System Theory, University of Stuttgart
