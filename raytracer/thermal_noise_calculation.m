% Calculate the power of thermal noise.

function N_T = thermal_noise_calculation(f_s, N_F)

k = 1.38e-23;
T0 = 290;
N_F_lin = 10^(N_F / 10);
N_T = 10 * log10(k * T0 * f_s/2 * N_F_lin);

end