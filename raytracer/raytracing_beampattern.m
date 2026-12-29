% Traces the clutter rays (tx to rx with up to 4 reflections) in the room
% model (glTF) and adds the gains of the measured antenna pattern.

function rays = raytracing_beampattern(model, pos_tx, f, P_T, pos_rx, antennaPattern, orientation)

viewer = siteviewer(SceneModel=model);

%% Antenna Analysis (now with real, measured pattern)
antennaObject = tilted_antenna(antennaPattern, orientation);

tx = txsite("cartesian", ...
    "Antenna", "isotropic", ...
    "AntennaPosition", pos_tx, ...
    'TransmitterFrequency', f, ...
    'TransmitterPower', P_T);

rx = rxsite("cartesian", ...
    "Antenna", "isotropic", ...
    "AntennaPosition",pos_rx);

pm = propagationModel("raytracing", ...
    CoordinateSystem="cartesian", ...
    AngularSeparation=0.3, ...
    MaxNumReflections=4, ...
    SurfaceMaterial='auto', ...
    MaxAbsolutePathLoss=150,...
    MaxRelativePathLoss=Inf,...
    MaxNumDiffractions=0,Method='sbr');
rays = raytrace(tx,rx,pm);
% The rays are traced with isotropic antennas: PathLoss then holds the
% propagation and reflection losses only (whether raytrace puts the pattern
% of the site antennas into PathLoss depends on the MATLAB release; R2023b
% does not). Add the gains (dB) of the measured pattern at the angles of
% departure and arrival. The pattern is measured above the horizon: rays
% from below the antenna get no power (floor, not visible in reality),
% horizontal rays the gain at el = 0 (1 deg tolerance, as the rx is offset
% by -1 mm in x, y and z).
for i = 1:numel(rays{1})
    AoD = rays{1}(i).AngleOfDeparture;
    AoA = rays{1}(i).AngleOfArrival;
    if AoD(2) < -1 || AoA(2) < -1
        rays{1}(i).PathLoss = Inf;
        continue;
    end
    G_T = pattern(antennaObject, f, AoD(1), max(AoD(2), 0), 'Normalize', false, 'Type', 'powerdB');
    G_R = pattern(antennaObject, f, AoA(1), max(AoA(2), 0), 'Normalize', false, 'Type', 'powerdB');
    rays{1}(i).PathLoss = rays{1}(i).PathLoss - G_T - G_R;
end
close(viewer)

end
