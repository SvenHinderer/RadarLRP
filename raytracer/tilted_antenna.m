% Antenna element with the measured pattern, rotated by the heading of the AMR.

function antennaObject = tilted_antenna(antennaPattern, orientation)

antennaPattern = antennaPattern/2; % /2 in dB because we measured G^2 not G
% the pattern is measured at az = -180:2:180; the last row repeats the first
az = -180:2:178;
el = 0:2:90;
antennaPattern = antennaPattern(1:end-1, :);

% Adjust azimuth with tilt
tilt = quat2deg(orientation);
tilt = tilt(1);
tiltedAz = az + tilt;

% Normalize to the range [-180, 180)
tiltedAz = mod(tiltedAz + 180, 360) - 180;
tiltedAz(tiltedAz >= 180) = tiltedAz(tiltedAz >= 180) - 360; % mod rounded up to 360
% Ensure the azimuth values are strictly increasing
[tiltedAz, idx] = sort(tiltedAz);
tiltedPattern = antennaPattern(idx, :);

% close pattern at -180 and 180 az (the same direction): interpolated
% between the last and the first azimuth
w = (tiltedAz(1) + 180) / (tiltedAz(1) + 360 - tiltedAz(end));
edgePattern = (1-w) * tiltedPattern(1,:) + w * tiltedPattern(end,:);
tiltedAz = [tiltedAz, 180];
tiltedPattern = [tiltedPattern; edgePattern];
if tiltedAz(1) > -180
    tiltedAz = [-180, tiltedAz];
    tiltedPattern = [edgePattern; tiltedPattern];
end
phasePattern = zeros(size(transpose(tiltedPattern))); % dummy phase

antennaObject = phased.CustomAntennaElement('AzimuthAngles',tiltedAz, 'ElevationAngles',el,...
    'MagnitudePattern',transpose(tiltedPattern), 'PhasePattern',phasePattern);

end
