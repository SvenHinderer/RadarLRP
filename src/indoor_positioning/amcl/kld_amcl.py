"""KLD-AMCL for real (demonstrator) and simulated (ray tracing) data.

Measurement models (`meas_model`):
    'radar'        rD processing → OS-CFAR → weighted-mean (r, D) detections
    'theoretical'  noisy ground-truth (r, D) of the LRPs; bypasses the radar
                   detection chain
"""

from indoor_positioning.amcl.helpers import (
    LAYOUTS,
    calc_validation_thresh,
    create_PSO,
    expected_detections,
)
from indoor_positioning.radar.cfar import os_cfar_2d
from indoor_positioning.radar.clustering import wmean_target_estimate
from indoor_positioning.radar.radar import (
    plot_cfar,
    plot_range_doppler,
    range_Doppler,
)
from indoor_positioning.config import DATA_DIR
import argparse
import os
import re
import pickle
import shutil
import subprocess
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.constants import c as C0
from scipy.io import loadmat
from scipy.stats import norm
from shapely.geometry import Point
from shapely.ops import nearest_points

mpl.rcParams["mathtext.fontset"] = "custom"
mpl.rcParams["mathtext.rm"] = "Times New Roman"
mpl.rcParams["mathtext.it"] = "Times New Roman:italic"
mpl.rcParams["mathtext.bf"] = "Times New Roman:bold"
plt.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["mathtext.cal"] = "cmsy10"


# chirps per frame (Nd), per environment; the demo replica (raytrace files
# with 256 chirps) is processed with the Nd of the demo
ND = {"demo": 227, "raytrace": 128}

# The 4 GHz demo recordings contain 256 samples per chirp. We use the first
# 64 samples of each chirp at 1 GHz and the first 128 at 2 GHz.
#
# For ray-traced data, the requested bandwidth must match B in the file.
# At 2 GHz, each chirp has 128 samples in the small room, 256 in the medium
# room and 512 in the large room.
DEMO_BANDWIDTH = 4

# Bandwidth (Hz) covered by the samples of a chirp of the demo recordings:
# the radar starts sampling shortly after the start of its ramp. Value of
# sampling_bandwidth() in radar/radar.py (Infineon Radar SDK 3.5.0).
DEMO_SAMPLED_BANDWIDTH = 3969115321.405315

# KLD parameters per bandwidth B (GHz): x/y bin size in m, eps and delta of
# the KLD bound
BANDWIDTH = {
    1: dict(xy_bin=0.20, eps_kld=0.05, delta=0.05),
    2: dict(xy_bin=0.20, eps_kld=0.03, delta=0.03),
    4: dict(xy_bin=0.10, eps_kld=0.02, delta=0.02),
}

# result file prefix per measurement model (see mcl_filename())
RESULT_PREFIX = {"radar": "mcl", "theoretical": "mcl_ideal"}


def layout_of(environment, subfolder):
    """LRP layout of a data subfolder.

    The demo and its raytrace replica (demo_replica_clutter/<B>GHz,
    demo_replica_noclutter/<B>GHz) use the layout 'demo'. The other raytrace
    subfolders are named <layout> or <layout>_noclutter.
    """
    if environment == "demo" or subfolder.startswith("demo_replica_"):
        return "demo"
    if subfolder.endswith("_noclutter"):
        return subfolder[: -len("_noclutter")]
    return subfolder


def bandwidth_of(subfolder):
    """Bandwidth in GHz that a data subfolder is named after, e.g. 4 for
    'large_lrp/4GHz' or 'demo_replica_clutter/4GHz'; None for the others."""
    match = re.search(r"(\d+)GHz$", subfolder)
    return int(match.group(1)) if match else None


# radar
F_START = 59e9  # start frequency of all chirps (Hz); carrier = F_START + B/2
PRT = 220e-6 * 2  # chirp repetition time / slow-time sampling interval (s)
CHIRP_T = 400e-6  # duration of the chirps in the data (s)

# OS-CFAR: (2*15+1)^2 - (2*5+1)^2 = 840 reference cells, rank = 80 % of them
GUARD_CELLS = (5, 5)
TRAINING_CELLS = (10, 10)
OS_CFAR_RANK = int(0.8 * 840)

# range calibration of the demonstrator recordings: with the sampled
# bandwidth, the radar ranges read 0.5 cm longer on average than the surveyed
# geometry (Part I); simulated data shows no offset, so the correction
# applies to the demo environment only
DEMO_R_OFFSET = -0.005  # m

# the AMR decelerates at the end of a demonstrator recording and shakes, so
# the last two time steps (with ground truth) are not used in the recordings
# and in their simulated replica (same trajectories, waypoints_demo.txt)
DEMO_DROP_LAST = 2

# std of r (m) and D (m/s) in the theoretical measurement model
THEORETICAL_STD = 0.05

# frames with inflated measurement noise / compressed weights while converging
N_WARMUP = 10


def mcl_filename(seed, prefix="mcl"):
    """Result file of one seed in a run folder (<subfolder>/<run>/):
    <prefix>.pkl for seed 1, <prefix>_seed<s>.pkl for seed s > 1."""
    return f"{prefix}.pkl" if seed == 1 else f"{prefix}_seed{seed}.pkl"


def data_path(environment, subfolder, *parts):
    """<data folder>/<environment>/<subfolder>/<parts>; the data folder is
    <repository>/data or the one set with RADARLRP_DATA (see config.py)."""
    return os.path.join(DATA_DIR, environment, subfolder, *parts)


class MCL_Particle:
    """MCL particle. One object per particle keeps the logic simple, at the
    cost of slow loops (not real-time)."""

    def __init__(self, pso, n_init_particles, radar_z):
        """
        Parameters
        ----------
        pso : See pso in MCL.__init__()
        n_init_particles : See n_init_particles in MCL.__init__()
        radar_z : See radar_z in MCL.__init__()
        """
        pos = pso.place_LRPs(1, replace=True, boundary="walls")
        x = pos[0]
        y = pos[1]
        phi = np.random.uniform(0, 2 * np.pi, 1)

        # initial particle pose (x, y, z, phi)
        self.pose = np.r_[x, y, radar_z, phi]

        self.weight = 1.0 / n_init_particles

    def clone(self):
        p = MCL_Particle.__new__(MCL_Particle)
        p.pose = self.pose.copy()
        p.weight = self.weight
        return p


class MCL:
    """Monte Carlo localization (KLD sampling) of the AMR."""

    def __init__(
        self,
        pso,
        n_init_particles,
        min_particles,
        n_positioning_particles,
        positioning_radius,
        gating_prob,
        radar_z,
        environment,
        filename,
        rot_std,
        B,
        delta_t,
        rate_fa,
        subfolder,
        meas_model="radar",
        plot=False,
        seed=1,
    ):
        """
        Parameters
        ----------
        pso : LRP_Placement
            Room and LRP placement; computes the visible LRPs with shadowing.
        n_init_particles : int
            Number of particles at initialization; upper bound (N_max) of the
            number of particles in each KLD step.
        min_particles : int
            Lower bound (N_min) of the number of particles in each KLD step.
        n_positioning_particles : int
            Maximum number of particles in the robust mean position estimate.
        positioning_radius : float
            Radius (m) around the best particle (largest weight) within which
            particles enter the robust mean.
        gating_prob : float
            Probability that a measurement falls into the gate of an LRP.
        radar_z : float
            Height of the radar on the AMR in m.
        environment : str
            'demo' or 'raytrace'; sets the chirps per frame Nd (227 / 128;
            227 for the demo replica).
        filename : str
            Data file in the <environment>/<subfolder> folder.
        rot_std : float
            Std of the odometry heading change in rad.
        B : int
            Bandwidth in GHz (1, 2 or 4); sets the KLD parameters and the
            fast-time samples per chirp Nr (see DEMO_BANDWIDTH).
        delta_t : float
            Time between radar frames in s (the demo always uses 0.6 s).
        rate_fa : float
            False alarm rate of the OS-CFAR.
        subfolder : str
            Data subfolder of the environment; the results are saved there.
        meas_model : str
            'radar' or 'theoretical' (see the module docstring); results are
            saved as mcl*.pkl / mcl_ideal*.pkl.
        plot : bool
            If True, save the frames of plot_kinds() of every step (only the
            particles for 'theoretical') and make videos from them at the end
            (slow).
        seed : int
            Seed number (1, 2, …). Only used for the result file name
            (see mcl_filename()); the RNG itself is seeded by the caller.
        """
        if environment not in ND:
            raise ValueError(
                f"environment must be one of {list(ND)}, "
                f"not {environment!r}"
            )
        if meas_model not in RESULT_PREFIX:
            raise ValueError(
                f"meas_model must be one of {list(RESULT_PREFIX)}, "
                f"not {meas_model!r}"
            )
        if B not in BANDWIDTH:
            raise ValueError(
                f"B must be one of {list(BANDWIDTH)} (GHz), not {B!r}"
            )
        if bandwidth_of(subfolder) not in (None, B):
            # the results are saved in the subfolder, so its name has to
            # tell their bandwidth
            raise ValueError(
                f"B = {B} GHz does not match the subfolder {subfolder!r}"
            )

        # plot font size
        self.fs = 30

        self.pso = pso
        self.n_init_particles = n_init_particles
        self.min_particles = min_particles
        self.n_positioning_particles = n_positioning_particles
        self.positioning_radius = positioning_radius
        self.gating_prob = gating_prob
        dim = 2  # measurement (r, D); possibly extendable (angle, RCS, polarimetry)
        self.gating_thresh = calc_validation_thresh(self.gating_prob, dim)
        self.radar_z = radar_z
        self.environment = environment
        self.rot_std = rot_std
        self.eps = 1e-12
        self.B = B
        self.delta_t = 0.6 if environment == "demo" else delta_t
        self.rate_fa = rate_fa
        self.subfolder = subfolder
        self.meas_model = meas_model
        self.plot = plot
        self.seed = seed

        replica = subfolder.startswith("demo_replica_")
        self.Nd = ND["demo" if replica else environment]

        # KLD parameters
        self.x_bin_size = BANDWIDTH[B]["xy_bin"]
        self.y_bin_size = BANDWIDTH[B]["xy_bin"]
        self.theta_bin_size = 2 * np.pi / 360 * 5
        self.eps_kld = BANDWIDTH[B]["eps_kld"]
        self.z_kld = norm.ppf(1 - BANDWIDTH[B]["delta"])

        self.particles = []

        # pre-computed vision polygons (where the LRPs are visible)
        self.vision_polys = self.pso.calculate_shadow_map()[1]

        self.filename = data_path(environment, subfolder, filename)
        # results and frames of this run: <subfolder>/<n>/
        self.data_dir = os.path.splitext(self.filename)[0]
        if environment == "demo" and not os.path.isfile(self.filename):
            # The demo recordings are stored in the folder of
            # the bandwidth they were recorded with (.../4GHz/<n>.pkl); the
            # lower bandwidths are emulated from the same recording.
            recorded = re.sub(r"\d+GHz$", f"{DEMO_BANDWIDTH}GHz", subfolder)
            self.filename = data_path(environment, recorded, filename)
        os.makedirs(self.data_dir, exist_ok=True)
        if self.plot:
            for kind in self.plot_kinds():
                os.makedirs(os.path.join(self.data_dir, kind), exist_ok=True)

        # data_B: bandwidth (GHz) of the chirps in the data
        if environment == "demo":
            self.data_B = DEMO_BANDWIDTH
            self.load_demo()
        else:
            self.load_raytrace()

        # chirps truncated to the first B / data_B of their fast-time samples
        n_fast = self.cubes.shape[-1]
        Nr = n_fast * B / self.data_B
        if B > self.data_B or Nr != int(Nr):
            raise ValueError(
                f"B = {B} GHz is not possible with this data "
                f"({self.data_B:g} GHz chirps, {n_fast} samples)"
            )
        self.Nr = int(Nr)

        # carrier (center) frequency of the (truncated) chirps,
        # e.g. 61 GHz at 4 GHz, 60 GHz at 2 GHz, 59.5 GHz at 1 GHz
        self.fc = F_START + self.B * 1e9 / 2

        # share of the bandwidth covered by the samples (demo: see
        # DEMO_SAMPLED_BANDWIDTH)
        sampled = 1
        if environment == "demo":
            sampled = DEMO_SAMPLED_BANDWIDTH / (self.data_B * 1e9)

        # range-Doppler coupling: a chirp reads the range r + (fc T / B) * D;
        # T / B is not changed by truncating the chirps
        self.coupling = self.fc * CHIRP_T / (self.data_B * sampled * 1e9)

        # range / velocity resolution of the rD maps
        self.range_res = C0 / (2 * (self.B * sampled * 1e9))
        self.vel_res = C0 / (2 * self.fc * PRT * self.Nd)

        for i in range(n_init_particles):
            particle = MCL_Particle(self.pso, n_init_particles, radar_z)
            self.particles.append(particle)

    # --- Data ---
    def load_demo(self):
        """Demonstrator: radar cubes with GroundGazer (GG) ground truth.
        Odometry is simulated from the ground truth."""
        with open(self.filename, "rb") as file:
            data = pickle.load(file)

        # frames 0-1 have no radar cube, frames 0-5 no GG label
        # (frame 5 is kept, but its NaN label is never used)
        start_idx = 5
        cubes = np.array(data["radar_cubes"][start_idx:])

        pos_z = np.repeat(self.radar_z, len(data["x"]))
        pos_gt = np.c_[
            np.array(data["x"], dtype=np.float32) / 100.0,
            np.array(data["y"], dtype=np.float32) / 100.0,
            pos_z,
        ][start_idx:]

        r = expected_detections(pos_gt, self.pso, self.vision_polys)[0]

        # GG samples at t_demo / 5 = 120 ms for better smoothed trajectories
        # and reduced time offset w.r.t. RadarLRP
        D = (
            np.r_[np.zeros((1, 4), dtype=np.float32), np.diff(r, axis=0)]
            / 0.12
        )

        # The recording has filler cubes (copies of the last recorded cube)
        # at every camera frame → only keep the frames with a new radar cube.
        diff_cubes = np.sum(np.diff(cubes, axis=0), axis=(-1, -2))
        diff_cubes = np.r_[0.0, diff_cubes]
        rad_idx = np.nonzero(diff_cubes)[0]

        # GT at radar triggers, shifted by hand for best match with GG labels;
        # drop the last radar frame if the GT ends before it,
        # then the last two frames (see DEMO_DROP_LAST)
        rad_idx = rad_idx[rad_idx + 2 < len(pos_gt)][:-DEMO_DROP_LAST]
        gt_idx = rad_idx + 2

        self.cubes = cubes[rad_idx]
        self.pos_gt = pos_gt[gt_idx]
        self.r = r[gt_idx]
        self.D = D[gt_idx]

        # simulated noisy odometry (from the GG positions)
        diff_dist_xy = np.r_[
            np.zeros((1, 2)), np.diff(self.pos_gt[:, :2], axis=0)
        ]
        distance = np.sqrt(np.sum(diff_dist_xy**2, axis=-1))
        v_abs = np.abs(distance) / self.delta_t

        theta = np.array(data["theta"][start_idx:])[gt_idx]
        angle_diff = np.r_[0.0, np.diff(theta)]

        v_abs_noise = np.random.normal(
            scale=0.01 + v_abs / 20, size=len(v_abs)
        )
        v_abs = v_abs + v_abs_noise
        angle_noise = np.random.normal(scale=self.rot_std, size=len(v_abs))

        self.distance = distance + v_abs_noise * self.delta_t
        self.angle_diff = angle_diff + angle_noise
        self.v_abs = v_abs

    def load_raytrace(self):
        """Ray-tracing simulation: radar cubes with exact ground truth.
        Odometry is simulated from the ground truth."""
        mat = loadmat(self.filename)
        data = mat["data"]

        # bandwidth the chirps were simulated with (stored by the raytracer)
        self.data_B = float(np.squeeze(mat["B"])) / 1e9

        # the file has to be simulated with the settings of this run
        lrp_pos = np.stack([np.ravel(mat[k]) for k in ("x_list", "y_list", "z_list")])
        room = LAYOUTS[layout_of(self.environment, self.subfolder)]["room"]
        checks = {
            "room model": str(np.squeeze(mat["model"])) == room + ".gltf",
            "LRP positions (data/lrp_placements.json)": (
                lrp_pos.shape == self.pso.pos[:3].shape
                and np.allclose(lrp_pos, self.pso.pos[:3], atol=1e-6)
            ),
            "bandwidth B": self.data_B == self.B,
            "carrier frequency f": np.isclose(
                np.squeeze(mat["f"]), F_START + self.data_B * 1e9 / 2
            ),
            "chirp repetition time T_p": np.isclose(np.squeeze(mat["T_p"]), PRT),
            "chirp duration T": np.isclose(np.squeeze(mat["T"]), CHIRP_T),
            "frame period deltat": np.isclose(
                np.squeeze(mat["deltat"]), self.delta_t
            ),
        }
        wrong = [name for name, ok in checks.items() if not ok]
        if wrong:
            raise ValueError(
                f"{self.filename} does not match this run: {', '.join(wrong)}"
            )

        # LRPs inside the cone of the radar main lobe: 3D range up to the
        # cone edge at the height of the LRPs
        pso = self.pso
        max_r = (pso.max_z - pso.min_dist_wall_LRP - pso.amr_z) / np.cos(
            pso.beamwidth
        )
        r = data["r"][0, 0]
        vis_mask = r < max_r
        self.r = r * vis_mask
        self.D = data["D"][0, 0] * vis_mask

        self.pos_gt = data["pos_gt"][0, 0]
        self.cubes = np.transpose(data["cubes"][0, 0], axes=[0, 2, 1])

        v = data["vel_gt"][0, 0]

        if self.subfolder.startswith("demo_replica_"):
            n = len(self.pos_gt) - DEMO_DROP_LAST
            self.r, self.D, self.pos_gt, self.cubes, v = (
                self.r[:n], self.D[:n], self.pos_gt[:n], self.cubes[:n], v[:n]
            )

        v_abs = np.sqrt(v[:, 0] ** 2 + v[:, 1] ** 2)

        # simulated noisy odometry
        diff_dist_xy = np.r_[
            np.zeros((1, 2)), np.diff(self.pos_gt[:, :2], axis=0)
        ]
        distance = np.sqrt(np.sum(diff_dist_xy**2, axis=-1))
        # heading at the frame times, as the GG heading of the demonstrator
        heading = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))

        v_abs_noise = np.random.normal(scale=0.01 + v_abs / 20, size=len(v))
        v_abs = v_abs + v_abs_noise
        angle_noise = np.random.normal(scale=self.rot_std, size=len(v))

        self.distance = distance + v_abs_noise * self.delta_t
        self.angle_diff = np.r_[0.0, 0.0, np.diff(heading)[1:]] + angle_noise
        self.v_abs = v_abs

    # --- Measurements ---
    def range_doppler_map(self, step):
        """Power rD map of frame `step` (first Nd chirps, first Nr fast-time
        samples, i.e. the chirps truncated to bandwidth B)."""
        cube = self.cubes[step][: self.Nd, : self.Nr]
        return np.abs(range_Doppler(cube)) ** 2

    def detect(self, step):
        """Detections [(r0, D0), ...] of frame `step`."""
        if self.meas_model == "theoretical":
            r = self.r[step] + np.random.normal(
                scale=THEORETICAL_STD, size=self.r[step].shape
            )
            D = self.D[step] + np.random.normal(
                scale=THEORETICAL_STD, size=self.D[step].shape
            )
            return np.c_[r, D]

        rD = self.range_doppler_map(step)
        if self.plot:
            plot_range_doppler(rD, self.range_res, self.vel_res, fs=self.fs)
            self.plot_gt_detections(step)
            self.save_frame("maps", step)

        cfar = os_cfar_2d(
            rD,
            guard_cells=GUARD_CELLS,
            training_cells=TRAINING_CELLS,
            rate_fa=self.rate_fa,
            rank_k=OS_CFAR_RANK,
        )
        dets = wmean_target_estimate(rD, cfar, self.range_res, self.vel_res)
        if self.environment == "demo" and dets.size:
            dets[:, 0] += DEMO_R_OFFSET
        if dets.size:
            dets[:, 0] -= self.coupling * dets[:, 1]

        if self.plot:
            plot_cfar(cfar, self.range_res, self.vel_res, fs=self.fs)
            self.plot_gt_detections(step)
            plt.scatter(
                dets[:, 1],
                dets[:, 0],
                marker="+",
                color="green",
                s=100,
                linewidths=1.5,
            )
            self.save_frame("cfar", step)

        return dets

    # --- Particle filter ---
    def motion_update(self, particle, step):
        """Piecewise linear motion model with the noisy odometry.

        Moves the particle in place and returns the distance it traveled.
        """
        if step == 0:
            distance = 0.0
            angle_diff = 0.0
        else:
            v_abs = self.v_abs[step]
            v_abs_noise = np.random.normal(scale=0.01 + v_abs / 20) * 1.5
            distance = self.distance[step] + v_abs_noise * self.delta_t
            angle_diff = (
                self.angle_diff[step]
                + np.random.normal(scale=self.rot_std) * 1.5
            )

        # the heading is the heading at the frame time, so the step goes
        # along the mean of the old and the new heading
        mid = particle.pose[3] + angle_diff / 2
        heading = particle.pose[3] + angle_diff
        dx = distance * np.cos(mid)
        dy = distance * np.sin(mid)

        particle.pose[0] += dx
        particle.pose[1] += dy
        particle.pose[3] = heading % (2 * np.pi)

        # project particles that shot over a room boundary (wall) back to the
        # closest point inside the room.
        self.room_boundary(particle)

        return np.sqrt(dx**2 + dy**2)

    def likelihood(self, particle, dets, travelled, step):
        """Measurement likelihood of `dets` for `particle` (unnormalized).

        NN assignment of the detections to the LRPs (many-to-one allowed, with
        merged expected detections).
        """
        # expected detections (r = 0: LRP not visible)
        r, rays = expected_detections(
            particle.pose[None, :], self.pso, self.vision_polys
        )
        r = r[0]
        rays = rays[0]

        # radial velocities from the particle velocity
        v = np.array((np.cos(particle.pose[3]), np.sin(particle.pose[3])))
        v = np.r_[v * (travelled / self.delta_t), 0.0]
        rays = rays / np.sqrt(np.sum(rays**2, axis=-1))[:, None]
        D = np.array([np.dot(v, ray) for ray in rays])

        LRP_ids = np.flatnonzero(r)
        n_lrp = len(r)
        n_det = len(dets)

        # noise parameters (inflated while the filter converges)
        sigma_r = 0.05 + self.range_res
        sigma_D = 0.05 + self.vel_res
        if step < N_WARMUP:
            sigma_r = sigma_r * (1 + (10 - step) / 10)
            sigma_D = sigma_D * (1 + (10 - step) / 10)
        inv_sigma_r2 = 1.0 / (sigma_r * sigma_r)
        inv_sigma_D2 = 1.0 / (sigma_D * sigma_D)

        # Each visible LRP takes the detection closest in range among those
        # inside its (r, D) gate; -1 = no detection in the gate (miss).
        best_det_idx = -np.ones(n_lrp, dtype=np.int32)
        best_maha_dist = np.full(n_lrp, 1000.0, dtype=np.float32)

        if n_det and len(LRP_ids):
            diff = np.c_[r, D][LRP_ids][:, None, :] - dets[None, :, :]
            range_maha = diff[:, :, 0] * diff[:, :, 0] * inv_sigma_r2
            maha = range_maha + diff[:, :, 1] * diff[:, :, 1] * inv_sigma_D2
            gate = maha <= self.gating_thresh

            range_maha[~gate] = np.inf
            best_det_local = np.argmin(range_maha, axis=1)
            best_dist = range_maha[np.arange(len(LRP_ids)), best_det_local]
            valid = np.isfinite(best_dist)

            best_det_idx[LRP_ids[valid]] = best_det_local[valid]
            best_maha_dist[LRP_ids[valid]] = best_dist[valid]

        assigned = best_det_idx >= 0
        assigned_counts = np.bincount(best_det_idx[assigned], minlength=n_det)

        # Gaussian in range, scaled with eta so that it is 1 at the gate
        # border; a miss counts like a detection at the gate border.
        norm_const = 1.0 / (np.sqrt(2.0 * np.pi) * sigma_r)
        eta = np.sqrt(2.0 * np.pi) * sigma_r * np.exp(0.5 * self.gating_thresh)

        LRP_probs = []
        for LRP_id in LRP_ids:
            meas_idx = best_det_idx[LRP_id]

            if meas_idx < 0:
                # missed detection
                prob = norm_const * np.exp(-0.5 * self.gating_thresh)

            else:
                if assigned_counts[meas_idx] == 1:
                    # unique assignment
                    maha_dist = best_maha_dist[LRP_id]
                else:
                    # many LRPs share one detection → mean expected range
                    dr = (
                        np.mean(r[best_det_idx == meas_idx])
                        - dets[meas_idx, 0]
                    )
                    maha_dist = dr * dr * inv_sigma_r2
                prob = norm_const * np.exp(-0.5 * maha_dist)

            LRP_probs.append(prob * eta + self.eps)

        if step < N_WARMUP:
            # only the best 4 factors; padded with 1.0 for safety, as particles
            # at the border may see only 3 LRPs (4 visible LRPs were only
            # checked for the grid cell centers)
            last = 4
            LRP_probs = np.array(LRP_probs + [1.0] * 10)
            LRP_probs = LRP_probs[np.argpartition(LRP_probs, -last)[-last:]]

        weight = np.prod(LRP_probs)
        if step < N_WARMUP:
            weight = weight ** (1 - (9 - step) / 10)

        return weight

    def get_bin_index(self, pose):
        """KLD histogram bin (x, y, theta) of a pose (x, y, z, theta)."""
        return (
            int(pose[0] // self.x_bin_size),
            int(pose[1] // self.y_bin_size),
            int(pose[3] // self.theta_bin_size),
        )

    def tracking_loop(self):
        """Runs the positioning and tracking loop and saves the result."""
        # number of position update steps (including initial position)
        steps = self.pos_gt.shape[0]
        self.pos_estimations = np.zeros((steps, 2))
        self.n_particles = np.zeros(steps, dtype=int)  # particles per step

        for step in range(steps):

            # 1) detections of this frame
            dets = self.detect(step)

            # Low-variance resampling: M = n_init_particles evenly spaced
            # pointers s + k/M (one random start s in [0, 1/M)) on the CDF of
            # the old weights give each old particle floor(M*w) or ceil(M*w)
            # entries. The list is shuffled, so the first n entries the KLD
            # loop takes are a random subset of it (if n = M: exactly
            # low-variance resampling).
            if step > 0:
                M = self.n_init_particles
                cdf = self.particle_weights.cumsum()
                # rounding: the last pointer must not run past it
                cdf[-1] = 1.0
                pointers = (np.random.uniform() + np.arange(M)) / M
                order = np.random.permutation(
                    np.searchsorted(cdf, pointers, side="right")
                )

            # 2) KLD sampling (Table 8.4, Probabilistic Robotics, with
            # additional upper/lower bounds). Particle indices are taken from
            # the low-variance list instead of independent draws, which was
            # more robust for initialization, where independent drawing loses
            # many (good) particles.
            self.new_particles = []
            weight_sum = 0.0
            n = 0  # number of particles
            nx = 0  # KLD bound on the number of particles
            bins = set()  # occupied (x, y, theta) bins

            while (
                n < nx or n < self.min_particles
            ) and n < self.n_init_particles:

                if step == 0:
                    particle = self.particles[n]
                else:
                    particle = self.particles[order[n]].clone()

                travelled = self.motion_update(particle, step)
                particle.weight = self.likelihood(
                    particle, dets, travelled, step
                )

                self.new_particles.append(particle)
                weight_sum += particle.weight
                n += 1

                if step == 0:
                    nx = self.n_init_particles
                else:
                    occupancy_bin = self.get_bin_index(particle.pose)
                    if occupancy_bin not in bins:
                        bins.add(occupancy_bin)
                        k = len(bins)
                        if k > 1:
                            nx = (
                                (k - 1)
                                / (2 * self.eps_kld)
                                * (
                                    1
                                    - 2 / (9 * (k - 1))
                                    + np.sqrt(2 / (9 * (k - 1))) * self.z_kld
                                )
                                ** 3
                            )

            # 3) normalize weights and estimate the position
            weights = []
            for particle in self.new_particles:
                particle.weight /= weight_sum
                weights.append(particle.weight)

            self.n_particles[step] = n
            self.pos_estimations[step] = self.positioning(weights)

            # for the next KLD time step
            self.particles = self.new_particles
            self.particle_weights = np.asarray(weights)

            print(f"({step} / {steps - 1})  n = {n}, nx = {nx:.0f}")
            if self.plot:
                self.plot_particles(self.particle_weights, step)

        if self.plot:
            self.make_videos()

        file_path = os.path.join(
            self.data_dir,
            mcl_filename(self.seed, RESULT_PREFIX[self.meas_model]),
        )
        # The radar cubes are a copy of the input data and would make up about
        # 99 % of the file, so the result is saved without them. filename and
        # data_dir are left out as well: they are absolute paths of the
        # machine the run was made on (config.py), and no code that loads a
        # result file uses them.
        not_saved = {
            a: vars(self).pop(a) for a in ("cubes", "filename", "data_dir")
        }
        # written under a temporary name: an interrupted run leaves no result
        # file that a later run would skip
        try:
            with open(file_path + ".tmp", "wb") as f:
                pickle.dump(self, f)
        finally:
            vars(self).update(not_saved)
        os.replace(file_path + ".tmp", file_path)

    def room_boundary(self, particle):
        """Project a particle outside the room back into the room.
        --> see LRP_Placement.room_boundary(), which does the same thing
        with the buffer poly instead of the wall poly as boundary.
        """
        point = Point(particle.pose[:2])

        if not (
            self.pso.room_poly_walls.contains(point)
            or self.pso.room_poly_walls.exterior.contains(point)
        ):

            # closest point on the room poly
            nearest_poly_point = nearest_points(
                self.pso.room_poly_walls, point
            )[0]
            x, y = nearest_poly_point.x, nearest_poly_point.y

            # With polygon rooms there seem to be precision problems in
            # room_poly.exterior.contains(point) → set it slightly inside.
            eps = 1e-8
            particle.pose[0] = (1.0 + eps) * x - eps * particle.pose[0]
            particle.pose[1] = (1.0 + eps) * y - eps * particle.pose[1]

    def positioning(self, particle_weights):
        """Estimates the AMR position with a parametrizable version of
        robust mean.

        Later pos (and probably also the vel) should be smoothed, e.g. with
        Kalman using MCL estimates as inputs.
        """
        particle_weights = np.array(particle_weights)
        best_idx = np.argsort(particle_weights)[
            -self.n_positioning_particles :
        ]

        # x,y of the best particles
        best_particles = np.array(
            [self.new_particles[i].pose[:2] for i in best_idx]
        )
        best_particle = best_particles[-1]

        # from the n best particles consider only those within a certain
        # range to the best particle
        dist_to_best = np.sqrt(
            np.sum((best_particles - best_particle) ** 2, axis=-1)
        )
        dist_mask = dist_to_best <= self.positioning_radius

        best_weights = particle_weights[best_idx][dist_mask]
        best_weights = best_weights / np.sum(best_weights)

        # weighted average of the selected particles
        return np.matmul(best_weights, best_particles[dist_mask])

    def calc_error(self):
        """2D positioning errors of all time steps (after tracking_loop()).

        Returns
        -------
        error : np.ndarray
            Positioning error in m, shape (time steps,).
        """
        return np.linalg.norm(
            self.pos_gt[:, 0:2] - self.pos_estimations, ord=2, axis=1
        )

    # --- Plots ---
    def plot_kinds(self):
        """Frame folders written with plot=True."""
        if self.meas_model == "radar":
            return ["maps", "cfar", "amcl"]
        return ["amcl"]

    def save_frame(self, kind, step):
        path = os.path.join(self.data_dir, kind, f"frame_{step:04d}")
        plt.savefig(path + ".png", dpi=150)
        plt.savefig(path + ".pdf", dpi=300)  # dpi of the rasterized maps
        plt.close()  # important to avoid memory leak

    def plot_gt_detections(self, step):
        """True (D, r) of the visible LRPs as red x in the current rD plot."""
        vis = self.r[step] > 0
        plt.scatter(
            self.D[step, vis],
            self.r[step, vis],
            marker="x",
            color="red",
            s=100,
            linewidths=1.5,
        )

    def make_videos(self):
        """Videos of the saved frames: one per folder and all side by side."""
        if shutil.which("ffmpeg") is None:
            print("ffmpeg not found, no videos.")
            return

        ffmpeg = ["ffmpeg", "-y", "-loglevel", "error"]
        videos = []
        for kind in self.plot_kinds():
            video = os.path.join(self.data_dir, f"{kind}.mp4")
            print(f"Creating video: {video}")
            subprocess.run(
                [
                    *ffmpeg,
                    "-framerate",
                    "5",
                    "-i",
                    os.path.join(self.data_dir, kind, "frame_%04d.png"),
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # even size for yuv420p
                    "-pix_fmt",
                    "yuv420p",
                    video,
                ]
            )
            videos.append(video)

        if len(videos) > 1:
            # scale to a common height, the frames have different sizes
            inputs = [arg for video in videos for arg in ("-i", video)]
            scaled = "".join(
                f"[{i}:v]scale=-2:720[v{i}];" for i in range(len(videos))
            )
            stack = "".join(f"[v{i}]" for i in range(len(videos)))
            subprocess.run(
                [
                    *ffmpeg,
                    *inputs,
                    "-filter_complex",
                    f"{scaled}{stack}hstack=inputs={len(videos)}",
                    "-pix_fmt",
                    "yuv420p",
                    os.path.join(self.data_dir, "amr_tracking.mp4"),
                ]
            )

    def plot_particles(self, particle_weights, step):

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.tick_params(width=2)
        ax.tick_params(axis="both", labelsize=self.fs - 4)
        ax.set_xlabel("X (m)", fontsize=self.fs - 4)
        ax.set_ylabel("Y (m)", fontsize=self.fs - 4)

        if self.pso.max_y == 4:
            ax.set_xticks(ticks=np.arange(0, 4, 1))
            ax.set_yticks(ticks=np.arange(0, 5, 1))
        elif self.pso.max_y == 10:
            ax.set_xticks(ticks=np.arange(0, 11, 2))
            ax.set_yticks(ticks=np.arange(0, 11, 2))
        elif self.pso.max_y == 20:
            ax.set_xticks(ticks=np.arange(0, 21, 5))
            ax.set_yticks(ticks=np.arange(0, 21, 5))

        # ground truth trajectory
        ax.plot(self.pos_gt[:, 0], self.pos_gt[:, 1], color="green")
        ax.set_title("Particles & localization", fontsize=self.fs, pad=10)
        ax.grid(True)

        particle_pos = np.array([p.pose[:2] for p in self.particles])
        ax.scatter(
            x=particle_pos[:, 0],
            y=particle_pos[:, 1],
            c=particle_weights,
            s=20.0,
            cmap="viridis",
        )

        # true and estimated position at this step
        ax.scatter(
            x=self.pos_gt[step, 0],
            y=self.pos_gt[step, 1],
            marker="x",
            s=200.0,
            color="black",
            linewidth=2.0,
            label="GT",
        )
        ax.scatter(
            x=self.pos_estimations[step, 0],
            y=self.pos_estimations[step, 1],
            marker="x",
            s=200.0,
            color="red",
            linewidth=2.0,
            label="Est.",
        )

        # LRPs
        ax.scatter(
            x=self.pso.pos[0], y=self.pso.pos[1], color="black", linewidths=2
        )

        leg = plt.legend(loc="upper right", fontsize=self.fs - 8)
        leg.get_frame().set_linewidth(2)
        leg.get_frame().set_edgecolor("grey")

        ax.plot(
            self.pso.room_poly_walls.exterior.xy[0],
            self.pso.room_poly_walls.exterior.xy[1],
            color="black",
        )
        plt.tight_layout()
        plt.axis("equal")

        self.save_frame("amcl", step)


if __name__ == "__main__":

    environment = "raytrace"  # 'demo' or 'raytrace'
    meas_model = "radar"  # 'radar' or 'theoretical' (noisy GT, no radar chain)
    # data subfolders (see below) and runs (data files <n>.mat / <n>.pkl)
    subfolders = ["small_f1_rand_noclutter"]
    runs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    plot = 0  # save rD / CFAR / particle frames + videos (slow)
    skip_existing = 1  # don't recompute runs whose result file exists

    # Subfolders (they set the room and LRP layout, see layout_of()):
    # demo: 'small_lrp/<B>GHz' and 'large_lrp/<B>GHz' with B = 1, 2, 4;
    # raytrace: '<layout>' and '<layout>_noclutter' for the layouts in LAYOUTS
    # (helpers), e.g. 'medium_f1_opt', 'medium_f2_opt_10', 'medium_interpol_4',
    # and the demo replica
    # 'demo_replica_clutter/<B>GHz', 'demo_replica_noclutter/<B>GHz'.

    # Seeds to run, e.g. [1], [2, 3] or [1, 2, 3, 4, 5]. Run (seed s, file
    # <n>) is seeded with np.random.seed([SEED_BASE + s, n]), i.e. base seed
    # 42 for s = 1, …, 46 for s = 5: reproducible on its own, whatever else
    # runs in the same process, with different noise in the runs of a seed.
    # Results: <subfolder>/<n>/mcl.pkl for seed 1, mcl_seed<s>.pkl for s > 1
    # (mcl_ideal… for the theoretical model).
    seeds = [1]
    SEED_BASE = 41  # this makes Marvin very depressed

    # The settings above can also be given on the command line, e.g.
    # python kld_amcl.py --environment demo --subfolders small_lrp/4GHz --plot 1
    cli = argparse.ArgumentParser()
    cli.add_argument("--environment", default=environment, choices=ND)
    cli.add_argument("--meas_model", default=meas_model, choices=RESULT_PREFIX)
    cli.add_argument("--subfolders", nargs="+", default=subfolders)
    cli.add_argument("--runs", nargs="+", type=int, default=runs)
    cli.add_argument("--plot", type=int, default=plot)
    cli.add_argument("--skip_existing", type=int, default=skip_existing)
    cli.add_argument("--seeds", nargs="+", type=int, default=seeds)
    # in a Jupyter kernel, sys.argv holds the arguments of the kernel
    own_argv = sys.argv[0].endswith("kld_amcl.py")
    args = cli.parse_args(sys.argv[1:] if own_argv else [])
    environment, meas_model, plot = args.environment, args.meas_model, args.plot
    skip_existing, runs, seeds = args.skip_existing, args.runs, args.seeds
    # without a trailing /, which would hide the bandwidth of the subfolder
    subfolders = [s.rstrip("/") for s in args.subfolders]

    # max. number of particles N_max per room
    N_MAX = {"small": 15000, "medium": 75000, "large": 150000}

    mcl_params = {
        "min_particles": 500,
        "n_positioning_particles": 50,
        "positioning_radius": 0.3,
        "gating_prob": 0.5,
        "radar_z": 0.336,
        "environment": environment,
        "rot_std": (2 * np.pi) / 360 * 2,  # 2°
        # GHz. Subfolders named <B>GHz (demo and its simulated replica) are
        # run with their bandwidth, see below; this value is for the others.
        "B": 2,
        # s between two frames. The demo and its replica use 0.6, see below.
        "delta_t": 0.1,
        "rate_fa": 1e-8,
        "meas_model": meas_model,
        "plot": plot,
    }

    ext = ".pkl" if environment == "demo" else ".mat"

    for subfolder in subfolders:

        layout = layout_of(environment, subfolder)
        pso = create_PSO(layout)

        # N_max, bandwidth and frame period that belong to the data of the
        # subfolder
        params = dict(mcl_params)
        params["n_init_particles"] = N_MAX[LAYOUTS[layout]["room"]]
        if bandwidth_of(subfolder) is not None:
            params["B"] = bandwidth_of(subfolder)
        if subfolder.startswith("demo_replica_"):
            params["delta_t"] = 0.6

        # printed errors leave out the first steps (init)
        short = environment == "demo" or subfolder.startswith("demo_replica_")
        n_skip = 30 if short else 50

        for seed in seeds:

            result_file = mcl_filename(seed, RESULT_PREFIX[meas_model])
            errors = []

            for run in runs:

                filename = f"{run}{ext}"
                result_path = data_path(
                    environment, subfolder, str(run), result_file
                )
                if skip_existing and os.path.isfile(result_path):
                    print(
                        f"skip {subfolder}/{filename}, seed {seed}: "
                        f"{result_file} exists"
                    )
                    continue

                print(
                    f"\n=== {subfolder}/{filename} ({layout}), seed {seed} ==="
                )
                np.random.seed([SEED_BASE + seed, run])

                mcl = MCL(
                    pso=pso,
                    filename=filename,
                    subfolder=subfolder,
                    seed=seed,
                    **params,
                )
                mcl.tracking_loop()

                error = mcl.calc_error()[n_skip:]
                errors.append(error)
                print(f"mean error from step {n_skip}: {np.mean(error):.3f} m")

            if errors:
                print(
                    f"\n{subfolder}, seed {seed}: mean error from step {n_skip} "
                    f"over {len(errors)} runs: {np.mean(np.concatenate(errors)):.3f} m"
                )
