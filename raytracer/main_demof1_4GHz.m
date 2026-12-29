% The main code to import and run overall functions. One run simulates the
% radar data of all trajectories with clutter and, from the same rays and
% noise, without clutter (LRPs only), and saves both.
clear;
close all;
clc;

% Replica of the demo at B = 4 GHz: small room, LRP layout of the
% demonstrator, demo trajectories. There is one script per bandwidth
% (main_demof1_1GHz, _2GHz, _4GHz; they differ only in B), so that the
% bandwidths can run in parallel.

% LRP layout: the one installed in the demonstrator
layout = 'demo';

% LRP positions of the layout. ../data/lrp_placements.json holds the positions
% of all layouts and is also read by the Python code (LAYOUTS in
% amcl/helpers.py).
placements = jsondecode(fileread('../data/lrp_placements.json'));
x_list = placements.(layout).x(:).';
y_list = placements.(layout).y(:).';
z_list = placements.(layout).z * ones(size(x_list));

% Radar params
P_T = 175;
N_F = 67; % noise figure (dB): tunes the noise level
B = 4e9;

% max. range the radar has to cover in this room (m): small 5, medium 10,
% large 20. Together with B it sets the fast-time sampling (see below).
r_max = 5;

% output folders in ../data/raytrace/:
% demo_replica_clutter/<B>GHz/ with clutter, demo_replica_noclutter/<B>GHz/
% with the LRPs only
out_dir = sprintf('../data/raytrace/demo_replica_clutter/%gGHz', B/1e9);
out_dir_noclutter = sprintf('../data/raytrace/demo_replica_noclutter/%gGHz', B/1e9);

% the patterns for respective BW
rcs_pattern = readmatrix(sprintf('../data/pattern/octahedral/octahedral_%.1fGHz.csv', B/1e9));
antennaPattern = readmatrix(sprintf('../data/pattern/radar/Rx2_%.1fGHz.csv', B/1e9));

% the room model
model = 'small.gltf';

% trajectories: one N x 3 matrix (x, y, z in m per time step) each
waypointsList = load_waypoints('demo');

c = physconst('LightSpeed');
f = 59e9 + B/2; % carrier = centre of the chirp (all chirps start at 59 GHz)
lambda = c/f;
T = 2*200e-6;
T_p = 2*220e-6;
% Fast-time sampling (only I channel --> real samples). A target at range r
% gives the beat frequency 2*B*r/(T*c), which has to stay below f_s/2, so the
% max. range is f_s*T*c/(4*B) = N_s/2 * delta_r. Per GHz of bandwidth and per
% 5 m of r_max: 160 kHz and 64 samples per chirp, i.e. here (r_max = 5 m)
%   B = 1 GHz: f_s = 160 kHz, N_s =  64
%   B = 2 GHz: f_s = 320 kHz, N_s = 128
%   B = 4 GHz: f_s = 640 kHz, N_s = 256
f_s = 160e3 * (B/1e9) * (r_max/5);
T_s = 1/f_s;
N_s = round(f_s * T);
N_p = 256; % double Doppler res
beta_r = 1; % factor depending on the window function used before FFT along fast time
beta_v = 1; % factor depending on the window function used before FFT along slow time
% from the radar parameters follow the range and velocity resolutions
delta_r = c * beta_r / (2 * B); % the range resolution of the fast-time frequency
delta_v = c * beta_v / (2 * f * T_p * N_p);   % velocity resolution

R = 50;

if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
if ~exist(out_dir_noclutter, 'dir')
    mkdir(out_dir_noclutter);
end

% variables written to the .mat files ("data" is read by the Python AMCL)
save_vars = {'data', 'x_list', 'y_list', 'z_list', 'model', 'B', 'f', 'f_s', ...
    'T', 'T_p', 'N_s', 'N_p', 'r_max', 'delta_r', 'delta_v', 'deltat', ...
    'P_T', 'N_F', 'trajidx'};

% run_list.sh can limit the number of trajectories simulated per MATLAB
% session (environment variable RT_TRAJ_PER_SESSION); the next session then
% continues with the remaining trajectories. run_list.sh reads stopped_early
% after the script to see whether trajectories are left.
max_new = str2double(getenv('RT_TRAJ_PER_SESSION'));
if isnan(max_new)
    max_new = Inf;
end
n_new = 0;
stopped_early = false;

for trajidx = 1:numel(waypointsList)
    file = fullfile(out_dir, sprintf('%d.mat', trajidx));
    file_noclutter = fullfile(out_dir_noclutter, sprintf('%d.mat', trajidx));
    % restart after a crash: skip trajectories already simulated
    if is_simulated(file) && is_simulated(file_noclutter)
        fprintf('%s: trajectory %d already simulated, skipped\n', out_dir, trajidx);
        continue;
    end
    t_start = tic;
    % own seed per trajectory (42 for the first): the clutter jitter and the
    % noise do not depend on which trajectories were simulated before
    rng(41 + trajidx);

    waypoints = waypointsList{trajidx}';
    % start and end time of simulated trajectory
    start_time = 0.0;
    deltat = 0.6;
    end_time = deltat*(size(waypoints,2)-1);
    sim_times = start_time:deltat:end_time;
    n_timesteps = numel(sim_times);
    % init struct with all Matlab data to lead into Python AMCL
    data = struct();
    data.pos_gt = zeros(n_timesteps, 3);
    data.cubes = zeros(n_timesteps, N_s, N_p);
    data.vel_gt = zeros(n_timesteps, 2);
    data.r = zeros(n_timesteps, 100);
    data.D = zeros(n_timesteps, 100);
    % the same cubes without the clutter (LRPs + noise only)
    cubes_noclutter = zeros(n_timesteps, N_s, N_p);

    for t_idx = 1:numel(sim_times)
        disp(t_idx)
        t = sim_times(t_idx);
        [positions, orientations, velocities, pos_tx, orientation, v] = trajectory_generation(t,deltat,waypoints);
        % quasi-monostatic (monostatic doesn't work with the ray tracer but this is also closer to reality)
        pos_rx = pos_tx - .001;
        % clutter rays
        rays = raytracing_beampattern(model, pos_tx, f, P_T, pos_rx, antennaPattern, orientation);
        % LRP rays
        rays_reflector = reflector_los_beampattern(model, pos_tx, f, P_T, x_list, y_list, z_list);

        [pathloss_reflector, propagationdistances] = reflector_pathloss_beampattern(rays_reflector, ...
            lambda, orientation, antennaPattern, rcs_pattern);
        N_T = thermal_noise_calculation(f_s, N_F);
        % X_sum: clutter + LRPs + noise, X_sum_noclutter: LRPs + the same noise
        [X_sum, pathLosses, propagationDistance, AoAs, phaseShifts, v_ks, X_sum_noclutter] = sample_vector(rays, rays_reflector, pathloss_reflector, N_s, N_p, P_T, R, B, T_s, T, f, v, T_p, N_T);

        % add all the data per time step
        data.pos_gt(t_idx,:) = pos_tx;
        data.cubes(t_idx,:,:) = X_sum;
        cubes_noclutter(t_idx,:,:) = X_sum_noclutter;
        data.vel_gt(t_idx,:) = v(1:2);
        data.r(t_idx, 1:numel(propagationdistances)) = propagationdistances;
        data.D(t_idx, 1:numel(propagationdistances)) = v_ks;

    end
    % Each file is written under a temporary name and renamed when it is
    % complete, so a crash while saving never leaves a cut-off <n>.mat behind.
    % with clutter
    partial = fullfile(out_dir, sprintf('partial_%d.mat', trajidx));
    save(partial, save_vars{:});
    movefile(partial, file, 'f');
    % LRPs only: same file, but the cubes without the clutter
    data.cubes = cubes_noclutter;
    partial = fullfile(out_dir_noclutter, sprintf('partial_%d.mat', trajidx));
    save(partial, save_vars{:});
    movefile(partial, file_noclutter, 'f');
    fprintf('%s: trajectory %d done in %.1f min\n', out_dir, trajidx, toc(t_start)/60);

    close all;

    n_new = n_new + 1;
    if n_new >= max_new && trajidx < numel(waypointsList)
        stopped_early = true;
        break;
    end
end
