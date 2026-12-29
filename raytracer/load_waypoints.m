function waypointsList = load_waypoints(name)
% LOAD_WAYPOINTS  Trajectories of ../data/waypoints/waypoints_<name>.txt.
%
%   Cell array with one N x 3 matrix per trajectory: x, y, z (m) of the AMR
%   at each time step.
txt = fileread(['../data/waypoints/waypoints_' name '.txt']);
blocks = regexp(txt, 'waypoints\d+ = \[(.*?)\];', 'tokens');
waypointsList = cell(1, numel(blocks));
for i = 1:numel(blocks)
    waypointsList{i} = sscanf(strrep(blocks{i}{1}, ';', ' '), '%f', [3 Inf])';
end
% the rooms are evaluated with 10 trajectories of 200 positions
if ~strcmp(name, 'demo') && ~isequal(cellfun(@(w) size(w, 1), waypointsList), 200*ones(1, 10))
    error('waypoints_%s.txt: expected 10 trajectories with 200 positions', name);
end
end
