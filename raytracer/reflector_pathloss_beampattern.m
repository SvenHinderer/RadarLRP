% Path loss of the line-of-sight rays to the LRPs and back, with the measured
% antenna pattern of the radar and the RCS pattern of the LRPs.

function [pathloss, propagationdistances] = reflector_pathloss_beampattern(rays, lambda, orientation, antenna_pattern, rcs_pattern)

numRays = length(rays{1});
pathloss = zeros(1,numRays);

%% Antenna Properties
antennaObject = tilted_antenna(antenna_pattern, orientation);

% we now use an antenna for the RCS as well --> easier to interpolate
% and plot
phasePattern = zeros(size(transpose(rcs_pattern))); % dummy phase
az = -180:2:180;
el = -90:2:90;
rcsObject = phased.CustomAntennaElement('AzimuthAngles',az, 'ElevationAngles',el,...
    'MagnitudePattern',transpose(rcs_pattern), 'PhasePattern',phasePattern);

freq = 60e9;
AoDs = zeros(2, numRays);
propagationdistances = zeros(1, numRays);
for i = 1:numRays
    ray = rays{1}(i);
    AoDs(:,i) = ray.AngleOfDeparture;

    % antenna Gain
    G_T = pattern(antennaObject, freq, AoDs(1,i), AoDs(2,i),...
        'Normalize', false, 'Type', 'powerdB');

    propagationdistance = ray.PropagationDistance;
    propagationdistances(1, i) = propagationdistance;


    % the ray goes from the transmitter (radar) to the receiver
    % (reflector), thus for the reflector rcs(az, ele), we need the pattern 
    % amplitude at the AoA of the receiver 
    AoA = ray.AngleOfArrival;
    sigma = pattern(rcsObject, freq, AoA(1), AoA(2), 'Normalize', false, 'Type', 'powerdB');

    % antenna gain and rcs are both in log scale --> convert to lin.
    G_T = 10^(G_T/10);
    sigma = 10^(sigma/10);

    pathloss(1, i) = 10 * log10(G_T^2 * lambda^2 * sigma / (4 * pi)^3 / propagationdistance^4);

end

end
