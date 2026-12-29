% Poses (position, orientation, velocity) at the time points of the
% trajectory through the waypoints, and the pose at time t.

function [sampledPositions, sampledOrientations, sampledVelocities, position, orientation, velocity] = trajectory_generation(t, deltat, waypoints)

    time_points = 0:deltat:deltat*(size(waypoints,2)-1);

    trajectory = waypointTrajectory(waypoints', 'TimeOfArrival', time_points);
    trajectory.SampleRate = 1000/(deltat*1000); 
    
    % poses at the time points
    [sampledPositions, orientations, sampledVelocities] = lookupPose(trajectory, time_points);
    sampledOrientations = compact(orientations);

    time = t;
    queryTimes = time_points(1:end);
    xPos = interp1(queryTimes, sampledPositions(:,1), time, 'linear');
    yPos = interp1(queryTimes, sampledPositions(:,2), time, 'linear');
    zPos = interp1(queryTimes, sampledPositions(:,3), time, 'linear');

    xVel = interp1(queryTimes, sampledVelocities(:,1), time, 'linear');
    yVel = interp1(queryTimes, sampledVelocities(:,2), time, 'linear');
    zVel = interp1(queryTimes, sampledVelocities(:,3), time, 'linear');

    wOrien = interp1(queryTimes, sampledOrientations(:,1), time, 'linear');
    xOrien = interp1(queryTimes, sampledOrientations(:,2), time, 'linear');
    yOrien = interp1(queryTimes, sampledOrientations(:,3), time, 'linear');
    zOrien = interp1(queryTimes, sampledOrientations(:,4), time, 'linear');

    position = [xPos; yPos; zPos];
    velocity = [xVel; yVel; zVel];
    orientation = [wOrien, xOrien, yOrien, zOrien];
end
