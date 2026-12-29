"""Radar configuration of the recordings (Infineon Radar SDK), range and
range-Doppler FFT, and plots of the range-Doppler map and the CFAR mask.

init_radar_from_config() and get_radar_cube() follow the Python example code
of the Infineon Radar SDK (examples for the BGT60TR13C), and range_Doppler()
started from its helpers/DopplerAlgo.py and helpers/fft_spectrum.py (mean
removal, order of the steps); the windows, the range FFT and the scaling are
our own. The examples are Copyright (C) 2021-2022 Infineon Technologies AG,
BSD 3-Clause License: see LICENSE-Infineon in the root folder of the
repository.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from scipy import signal


def get_radar_cube(device):
    """Returns the raw ADC data cube of the next frame for one antenna."""
    frame_contents = device.get_next_frame()
    data_cube = frame_contents[0][0]

    return data_cube

def range_fft(cube, range_window):
    """Range FFT of the real-valued (in-phase only) baseband signal.

    The scaling preserves the energy of the windowed time-domain cube
    (Parseval's theorem).

    Parameters
    ----------
    cube : np.ndarray
        Baseband data cube of one antenna, shape (slow time, fast time).
    range_window : np.ndarray
        Window applied along fast time before the FFT.

    Returns
    -------
    r_fft : np.ndarray
        Complex range spectra of the chirps (positive frequencies, even number
        of samples), shape (slow time, fast time / 2 + 1).
    """
    num_samples = cube.shape[1]

    cube = cube * range_window 
    
    r_fft = np.fft.fft(cube, axis=-1)
    # positive frequencies only (the negative ones are complex conjugates)
    r_fft = r_fft[:,:num_samples // 2 + 1]

    
    # all bins but DC and Nyquist have a mirrored negative frequency: factor
    # sqrt(2), i.e., 2 in power, preserves the signal energy
    r_fft[:,1:r_fft.shape[-1]-1] *= np.sqrt(2)
    
    # 1/sqrt(N), i.e., 1/N in power, since the FFT sums over N samples
    r_fft *= 1 / np.sqrt(num_samples)

    return r_fft

def init_radar_from_config(sensor_type=None):
    """Returns the FMCW device with the configuration of the demonstrator
    recordings of the papers (needs the Infineon Radar SDK, ifxradarsdk).

    With a sensor_type, no radar has to be connected.
    """
    from ifxradarsdk.fmcw import DeviceFmcw
    from ifxradarsdk.fmcw.types import FmcwSimpleSequenceConfig, FmcwSequenceChirp

    device = DeviceFmcw(sensor_type=sensor_type)
    
    rx_antenna_idx = 1 # idx 1 is rx2 etc.
    config = FmcwSimpleSequenceConfig(
    frame_repetition_time_s=.4, # not used if data is collected at triggers
    chirp_repetition_time_s=0.000220*2,  # prt
    num_chirps=227,
    tdm_mimo=False,
    chirp=FmcwSequenceChirp(
        start_frequency_Hz=59_000_000_000,  
        end_frequency_Hz=63_000_000_000,   
        sample_rate_Hz=640000,
        num_samples=512 //2, # fast time samples per chirp
        rx_mask=(1 << rx_antenna_idx), # activate only antenna with rx_antenna_idx https://community.infineon.com/t5/Radar-sensor/RX-mask-setting-of-BGT60TR13C/td-p/669486
        tx_mask=1, # TX antenna 1 (the only one)
        tx_power_level=20,
        lp_cutoff_Hz=1280000, # low-pass cutoff; the SDK realizes 500 kHz, above the Nyquist frequency (320 kHz)
        hp_cutoff_Hz=80000,  # high-pass cutoff frequency
        if_gain_dB=30))
    
    sequence = device.create_simple_sequence(config)
    device.set_acquisition_sequence(sequence)
    
    return device

def sampling_bandwidth():
    """Returns the bandwidth (Hz) covered by the samples of a chirp of the
    demonstrator recordings.

    The radar starts sampling shortly after the start of its ramp, so the
    samples cover 3.969 GHz of the 4 GHz ramp (DEMO_SAMPLED_BANDWIDTH in
    kld_amcl.py).
    """
    from ifxradarsdk.common.common_types import RadarSensor

    device = init_radar_from_config(RadarSensor.BGT60TR13C)
    chirp_loop = device.get_acquisition_sequence().loop.sub_sequence.contents
    chirp = chirp_loop.loop.sub_sequence.contents.chirp

    return device.get_chirp_sampling_bandwidth(chirp)

def range_Doppler(cube):
    """Complex range-Doppler map: 2D FFT of the baseband signal (~ voltage).

    The CFAR detector uses abs(rD)**2 (~ power, square-law detector). The
    energy of the windowed data is preserved as in range_fft().

    Parameters
    ----------
    cube : np.ndarray
        Baseband data cube of one antenna, shape (slow time, fast time).

    Returns
    -------
    rD : np.ndarray
        Complex range-Doppler map, shape (range bins, Doppler bins) =
        (fast time / 2 + 1, slow time).
    """
    
    num_chirps, num_samples = cube.shape

    avgs = np.average(cube, 1)[:, None]

    # de-bias: the fast-time samples of each chirp get zero mean
    cube = cube - avgs

    # Hamming window for range processing (fast time)
    range_window = signal.windows.hamming(num_samples)
    
    # Hamming window for Doppler processing (slow time)
    doppler_window = signal.windows.hamming(num_chirps)
    
    r_fft = range_fft(cube, range_window)

    # switch axes for Doppler fft
    r_fft = np.transpose(r_fft)

    r_fft = np.multiply(r_fft, doppler_window)
        
    # Doppler FFT over the chirps (complex input: full spectrum)
    rD_fft = np.fft.fft(r_fft) / np.sqrt(num_chirps)
    
    # zero velocity/Doppler in the center
    rD_fft = np.fft.fftshift(rD_fft, 1)

    return rD_fft

def plot_range_doppler(rD, range_res, vel_res, fs):
    """Plots the range-Doppler map in dB.

    Parameters
    ----------
    rD : np.ndarray
        Range-Doppler map in linear power, shape (range bins, Doppler bins).
    range_res : float
        Range resolution (m).
    vel_res : float
        Velocity resolution (m/s).
    fs : int
        Font size.
    """
    num_samples, num_chirps = rD.shape
    
    # X: range axis, Y: velocity axis
    X = np.arange(0., num_samples * range_res, range_res)
    Y = (np.arange(num_chirps) - num_chirps // 2) * vel_res
    
    plt.figure(figsize=(10, 6))
    plt.title('Range-Doppler map', fontsize=fs, pad=10)
    
    # rasterized: one image inside a PDF, without seams between the cells
    plt.pcolormesh(Y, X, 10 * np.log10(rD), vmin=-80, vmax=00, rasterized=True)
    cbar = plt.colorbar()
    
    cbar.set_label(label='Power (dB)', fontsize=fs-4)
    cbar.ax.tick_params(labelsize=fs-4) 
    plt.xlabel('Velocity (m/s)', fontsize=fs-4)
    plt.ylabel('Range (m)', fontsize=fs-4)
    
    plt.xticks(fontsize=fs-4)
    plt.yticks(fontsize=fs-4)
    plt.grid(True)
    plt.tight_layout()

def plot_cfar(cfar, range_res, vel_res, fs):
    """Plots the binary CFAR mask.

    Parameters
    ----------
    cfar : np.ndarray
        Binary CFAR mask, shape (range bins, Doppler bins).
    range_res : float
        Range resolution (m).
    vel_res : float
        Velocity resolution (m/s).
    fs : int
        Font size.
    """
    num_samples, num_chirps = cfar.shape
    
    # X: range axis, Y: velocity axis
    X = np.arange(0., num_samples * range_res, range_res)
    Y = (np.arange(num_chirps) - num_chirps // 2) * vel_res

    # 0: background (white), 1: detection (black)
    norm = BoundaryNorm(boundaries=[-.5, 0.5, 1.5], ncolors=2)
    cmap = ListedColormap(['white', 'black'])
    
    plt.figure(figsize=(10, 6))
    plt.pcolormesh(Y, X, cfar, cmap=cmap, norm=norm, rasterized=True)
    cbar = plt.colorbar(ticks=[0, 1])
    cbar.ax.tick_params(labelsize=fs-8) 
    cbar.ax.set_yticklabels([r'$\mathcal{H}_0$', r'$\mathcal{H}_1$'])

    plt.title('CFAR mask & detections', fontsize=fs, pad=10)
    plt.xlabel('Velocity (m/s)', fontsize=fs-4)
    plt.ylabel('Range (m)', fontsize=fs-4)
    plt.xticks(fontsize=fs-4)
    plt.yticks(fontsize=fs-4)
    plt.grid(True)
    plt.tight_layout()
