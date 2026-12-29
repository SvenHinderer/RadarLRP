"""Target estimation from the CFAR output of a range-Doppler map: local maxima
of the detected bins, refined with the power-weighted mean of their
neighborhood.
"""
import numpy as np
from scipy.ndimage import maximum_filter


def wmean_target_estimate(rD, cfar_mask, range_res, vel_res):
    """Estimates target positions from CFAR detections using local maxima
    and power-weighted centroiding in their 3x3 neighborhood.

    Returns: array (number of targets, 2) of range (m) and velocity (m/s).
    """

    estimates = []

    # half width of the 3x3 neighborhood
    half = 1
    Nd = rD.shape[1]

    # reflect padding for the peak windows at the rD borders
    padded = np.pad(rD,
                    ((half, half), (half, half)),
                    mode="reflect")

    # local maxima among the detected bins of their 3x3 neighborhood (a
    # detected neighbor with the same power does not suppress a peak)
    detected = np.where(cfar_mask, rD, -np.inf)
    peaks = (detected >= maximum_filter(detected, size=2*half + 1,
                                        mode="constant", cval=-np.inf)) \
        & (cfar_mask != 0)

    for r, d in zip(*np.nonzero(peaks)):

        # weights: rD power around the peak
        weights = padded[
            r:r + 2*half + 1,
            d:d + 2*half + 1
        ]

        # Corresponding bin coordinates
        rr, dd = np.meshgrid(
            np.arange(r-half, r+half+1),
            np.arange(d-half, d+half+1),
            indexing="ij"
        )

        wsum = np.sum(weights)

        r_est = np.sum(rr * weights) / wsum
        d_est = np.sum(dd * weights) / wsum

        # bins to range and velocity (fftshift: zero Doppler at bin Nd // 2)
        estimates.append([
            r_est * range_res,
            d_est * vel_res - (Nd // 2) * vel_res
        ])

    return np.asarray(estimates).reshape(-1, 2)
