function done = is_simulated(file)
% IS_SIMULATED  True if a result file exists and can be read.
%
%   A file cut off by a crash or kill counts as not simulated.
done = false;
if ~exist(file, 'file')
    return;
end
try
    % who() reads only the headers; loading the last variable in the file
    % (they are stored sorted by name) fails for a file that was cut off
    done = ismember('data', who('-file', file)) && isfield(load(file, 'z_list'), 'z_list');
catch
    % unreadable file --> simulate again
end
end
