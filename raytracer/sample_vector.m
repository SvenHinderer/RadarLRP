% With the result of raytracing, the baseband signal is modeled here.
%
% X_sum:           clutter rays + LRPs + thermal noise
% X_sum_noclutter: LRPs + the same thermal noise (clutter rays left out), so
%                  the data with and without clutter come from one run.

function [X_sum, pathLosses, propagationDistance, AoAs, phaseShifts, v_ks, X_sum_noclutter] = sample_vector(rays, rays_reflector, pathloss_reflector, N_s, N_p, P_T, R, B, T_s, T, f, v, T_p, N_T)

numRays = length(rays{1});
numRays_reflector = length(rays_reflector{1});
wholeNum = numRays + numRays_reflector;
pathLosses = zeros(1, wholeNum);
propagationDistance = zeros(1, wholeNum);
AoAs = zeros(2, wholeNum);
phaseShifts = zeros(1,wholeNum);
X_sum = zeros(N_s,N_p);
X_sum_noclutter = zeros(N_s,N_p);
c = physconst('LightSpeed');
v_ks = zeros(1, numRays_reflector);

% Sample indices: fast time as a column, slow time (chirps) as a row. Used
% together in one expression they expand to the whole N_s x N_p frame, so
% every signal below is computed for all samples at once (no sample loops).
n_s = (0:N_s-1)';
n_p = 0:N_p-1;

for i = 1:numRays
    ray = rays{1}(i);

    pathLosses(1,i) = ray.PathLoss;
    propagationDistance(1,i) = ray.PropagationDistance / 2;
    AoAs(:,i) = ray.AngleOfArrival;
    phaseShifts(1,i) = ray.PhaseShift;

    % ignore cross-coupling and (in reality not visible) floor 
    % we don't even have the antenna pattern for the "below antenna" area 
    if propagationDistance(1,i) < 0.4
        continue;
    end

    az = deg2rad(AoAs(1, i));
    el = deg2rad(AoAs(2, i));
    d_x = cos(el) * cos(az);
    d_y = cos(el) * sin(az);
    d_z = sin(el);
    d = [d_x, d_y, d_z];
    
    for jit_it = 1:20

        % true (specular) reflection
        % specular weight
        weight_spec = .5;
        % scaling w.r.t. LRP power
        scaling = 10;
        if jit_it == 1
            % do nothing except scale the amplitude for energy conservation
            v_k = -dot(v, d);
            r = propagationDistance(1,i);
            P_R = P_T * 10^(-pathLosses(1,i)/10); %received power
            P_R = weight_spec * P_R * scaling;
        elseif jit_it <=10
            r = propagationDistance(1,i);
            v_k = -dot(v, d);

            v_k = v_k + (abs(v_k)/20) * randn();
            r = r + .1 * randn();

            P_R = P_T * 10^(-pathLosses(1,i)/10); %received power
            P_R = (1-weight_spec) / 19 * P_R * scaling;  

        else
            r = propagationDistance(1,i);
            v_k = -dot(v, d);

            v_k = v_k + (.01+(abs(v_k)/20)) * (rand()-0.5);
            r = r + .1 * (rand()-0.5);

            P_R = P_T * 10^(-pathLosses(1,i)/10); %received power
            P_R = (1-weight_spec) / 19 * P_R * scaling;   

        end

        U_R_a = sqrt(2*P_R * R);
        X_k = U_R_a * cos(-2*pi*(2*B*r*T_s*n_s/T/c + ...
            2*f*v_k*(T_p*n_p+T_s*n_s)/c + phaseShifts(1,i)));
        X_sum = X_sum + X_k;
    end

end

for i = numRays+1 : wholeNum
    ray = rays_reflector{1}(i-numRays);

    pathLosses(1,i) = pathloss_reflector(1, i-numRays) * (-1);
    propagationDistance(1,i) = ray.PropagationDistance;

    AoAs(:,i) = ray.AngleOfDeparture;
    phaseShifts(1,i) = ray.PhaseShift;

    az = deg2rad(AoAs(1, i));
    el = deg2rad(AoAs(2, i));
    d_x = cos(el) * cos(az);
    d_y = cos(el) * sin(az);
    d_z = sin(el);
    d = [d_x, d_y, d_z];
    v_k = -dot(v, d);
    v_ks(1, i-numRays) = v_k;

    P_R = P_T * 10^(-pathLosses(1,i)/10); %received power
    U_R_a = sqrt(2*P_R * R); % sinusoidal signal --> amplitude = rms * sqrt(2)
    X_k = U_R_a * cos(-2*pi*(2*B*propagationDistance(1,i)*T_s*n_s/T/c + 2*f*v_k*(T_p*n_p+T_s*n_s)/c + (2*propagationDistance(1,i)*f)/c));
    X_sum = X_sum + X_k;
    X_sum_noclutter = X_sum_noclutter + X_k;

end

% add Gaussian thermal noise with power P_n (N_T includes the noise figure)
P_noise = 10^(N_T/10);
V_noise = P_noise * R; % voltage noise variance = mean square voltage
Gaussian_noise = sqrt(V_noise) * randn(N_s, N_p); % real noise for I radar

X_sum = X_sum + Gaussian_noise;
X_sum_noclutter = X_sum_noclutter + Gaussian_noise;
end
