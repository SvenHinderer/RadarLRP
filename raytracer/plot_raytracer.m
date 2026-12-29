% Scene of the ray tracer (Part I, Fig. 1b): rays, antenna pattern of the
% radar and RCS patterns of the LRPs at one time step, traced as in the run
% scripts (main_*.m), saved with a color bar of the path loss as raytracer.pdf
% in part1/ of the paper (without the paper: ../plots/output/).
layout = 'large_f2_rand';
traj = 8;
t_idx = 71;

placements = jsondecode(fileread('../data/lrp_placements.json'));
room = placements.(layout).room;
x_list = placements.(layout).x(:).';
y_list = placements.(layout).y(:).';
z_list = placements.(layout).z * ones(size(x_list));
P_T = 175;
f = 60e9; % 59 GHz + B/2, B = 2 GHz
lambda = physconst('LightSpeed')/f;
deltat = 0.1;
antennaPattern = readmatrix('../data/pattern/radar/Rx2_2.0GHz.csv');
rcs_pattern = readmatrix('../data/pattern/octahedral/octahedral_2.0GHz.csv');
waypointsList = load_waypoints(room);
[~, ~, ~, pos_tx, orientation] = trajectory_generation((t_idx-1)*deltat, deltat, waypointsList{traj}');
pos_rx = pos_tx - .001;
rays = raytracing_beampattern([room '.gltf'], pos_tx, f, P_T, pos_rx, antennaPattern, orientation);
rays_reflector = reflector_los_beampattern([room '.gltf'], pos_tx, f, P_T, x_list, y_list, z_list);
pathloss_reflector = reflector_pathloss_beampattern(rays_reflector, lambda, orientation, antennaPattern, rcs_pattern);

% use the room with octahedrals for plotting (not simulation)
model = [layout '_plot.gltf'];
viewer = siteviewer(SceneModel=model, ShowOrigin=false, Position=[50 50 1600 1000]);
climits = [90, 150];
% raytracer rays
plot(rays{1}, ColorLimits = climits, ShowLegend = false)

% reflector rays with correct path loss
rays_reflector2 = rays_reflector{1};

for idx = 1:length(rays_reflector2)
    rays_reflector2(1,idx).PathLoss = -pathloss_reflector(idx);
end
plot(rays_reflector2, ColorLimits = climits, ShowLegend = false)

%% Radar pattern
% We plot 2-way pattern, no factor 1/2 as in code for G
az = -180:2:180;
el = 0:2:90;

% Adjust azimuth with tilt
tilt = quat2deg(orientation);
tilt = tilt(1);
% to avoid double azimuth values if tilt is integer
if mod(tilt, 1) == 0
    randomOffset = 1e-8 * rand(size(az)); % Small random values 
    az = az + randomOffset; 
end
tiltedAz = az + tilt; 

% Normalize to the range [-180, 180]
tiltedAz = mod(tiltedAz + 180, 360+1e-12) - 180;
% Ensure the azimuth values are strictly increasing
[tiltedAz, idx] = sort(tiltedAz);
tiltedPattern = antennaPattern(idx, :);

% close pattern, -180 and 180 az is equivalent
tiltedAz = cat(2, tiltedAz, 180);
tiltedPattern = cat(1, tiltedPattern, tiltedPattern(1,:));
phasePattern = zeros(size(transpose(tiltedPattern))); % dummy phase

antennaObject = phased.CustomAntennaElement('AzimuthAngles',tiltedAz, 'ElevationAngles',el,...
    'MagnitudePattern',transpose(tiltedPattern), 'PhasePattern',phasePattern);

tx = txsite("cartesian", ...
    "Antenna", antennaObject, ...
    "AntennaPosition", pos_tx, ...
    'TransmitterFrequency', f, ...
    'TransmitterPower', P_T);

pattern(tx, 'Transparency', 0.8, 'Resolution', 'high', 'Size', 4)
show(tx, ShowAntennaHeight=false)

%% Reflector patterns

phasePattern = zeros(size(transpose(rcs_pattern))); % dummy phase
az = -180:2:180;
el = -90:2:90;
rcsObject = phased.CustomAntennaElement('AzimuthAngles',az, 'ElevationAngles',el,...
    'MagnitudePattern',transpose(rcs_pattern), 'PhasePattern',phasePattern);

for idx = 1:length(rays_reflector2)

    rx = rxsite("cartesian", ...
    "Antenna", rcsObject, ...
    "AntennaPosition",rays_reflector2(idx).ReceiverLocation);

    pattern(rx, 60e9, 'Transparency', 0.7, 'Resolution', 'low', 'Size', 1)
    show(rx, ShowAntennaHeight=false)
end

%% Figure
% camera of the paper figure (m), set with internals of the site viewer (R2023b)
% after its camera flights to the patterns have ended
cam_pos = [-17.6, -15.29, 23.78];
cam_target = [9.6, 14.28, 2.5];
pause(5)
win = struct(struct(viewer).Visualizer).Window;
win.executeJS(sprintf(['S = document.querySelector("iframe").contentWindow.app._viewer._scene;' ...
    'S.zoomToTarget(%g, %g, %g, {x: %g*S.scaleFactor, y: %g*S.scaleFactor, z: %g*S.scaleFactor})'], ...
    cam_target, cam_pos - cam_target));
pause(3)
img = win.getScreenshot();
% crop the white margin
[rows, cols] = find(any(img < 230, 3));
img = img(min(rows):max(rows), min(cols):max(cols), :);

out_dir = fullfile('..', '..', 'part1');
if ~isfolder(out_dir)
    out_dir = fullfile('..', 'plots', 'output');
    [~, ~] = mkdir(out_dir);
end
% 10 cm wide, the left quarter for the color bar
fig = figure('Units', 'centimeters', 'Color', 'w', 'Position', [2 2 10 7.5*size(img, 1)/size(img, 2)]);
ax = axes(fig, 'Position', [0.25 0 0.75 1]);
image(ax, img);
axis(ax, 'image', 'off');
cax = axes(fig, 'Position', [0 0 0.01 1], 'Visible', 'off');
% the site viewer colors the path losses from climits(1) to climits(2) with
% the jet colormap from its last to its first color
colormap(cax, flipud(jet(256)));
clim(cax, climits);
% font as in the other figures (printed at about half size)
cb = colorbar(cax, 'Position', [0.02 0.12 0.04 0.76], 'FontSize', 14, 'FontName', 'Times New Roman', ...
    'Ticks', climits(1):10:climits(2));
cb.Label.String = 'Path loss (dB)';
exportgraphics(fig, fullfile(out_dir, 'raytracer.pdf'), 'ContentType', 'vector');
