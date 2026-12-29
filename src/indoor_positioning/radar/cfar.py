"""Ordered-statistics CFAR detector (OS-CFAR) for range-Doppler maps (power,
i.e., square-law detector).

On exponentially distributed noise, it keeps the designed false alarm rate
(see __main__).

See e.g. https://www.radartutorial.eu/01.basics/False%20Alarm%20Rate.en.html
"""
import numpy as np
from scipy.ndimage import rank_filter
from scipy.optimize import root_scalar
from scipy.special import comb, beta


def os_cfar_rate_fa(alpha_os, num_train_cells, rank_k, p_fa):
    """Equation used to solve for the OS-CFAR threshold multiplier."""
    return (
        rank_k
        * comb(num_train_cells, rank_k)
        * beta(alpha_os + num_train_cells - rank_k + 1, rank_k)
        - p_fa
    )


def os_cfar_2d(signal, guard_cells, training_cells, rate_fa, rank_k):
    """2D ordered-statistics CFAR (OS-CFAR).

    Parameters
    ----------
    signal : ndarray
        Range-Doppler map, shape (range bins, Doppler bins).
    guard_cells : tuple
        (G_r, G_d): guard cells on each side of the cell under test (CUT) in
        range and Doppler.
    training_cells : tuple
        (T_r, T_d): training cells on each side of the guard cells in range
        and Doppler.
    rate_fa : float
        Desired false alarm probability.
    rank_k : int
        Rank of the ordered statistic, counted from the smallest training
        cell (1 <= rank_k <= number of training cells).

    Returns
    -------
    detections : ndarray
        Binary detection map.
    """

    G_r, G_d = guard_cells
    T_r, T_d = training_cells

    window_r = T_r + G_r
    window_d = T_d + G_d

    num_train_cells = (
        (2 * window_r + 1) * (2 * window_d + 1)
        - (2 * G_r + 1) * (2 * G_d + 1)
    )

    if not (1 <= rank_k <= num_train_cells):
        raise ValueError(f"rank_k must be between 1 and {num_train_cells}")

    # Solve for OS threshold multiplier
    alpha_os = root_scalar(
        os_cfar_rate_fa,
        args=(num_train_cells, rank_k, rate_fa),
        bracket=[0.0, 1e6],
        method="brentq",
    ).root

    # training cells of a cell: the window without guard cells + CUT
    training = np.ones((2 * window_r + 1, 2 * window_d + 1), dtype=bool)
    training[T_r : T_r + 2 * G_r + 1, T_d : T_d + 2 * G_d + 1] = False

    # ordered statistic of every cell (map mirrored at its borders)
    noise_level = rank_filter(
        signal, rank=rank_k - 1, footprint=training, mode="mirror"
    )

    return (signal > alpha_os * noise_level).astype(np.uint8)

if __name__ == '__main__':
    # False alarm rate of the detector on noise only (power of complex
    # Gaussian noise is exponentially distributed), averaged over several
    # noise maps: one map of 128 x 256 cells has only about 33 false alarms.
    rng = np.random.default_rng(0)
    num_maps = 30
    guard_cells = (5, 5)
    training_cells = (10, 10)
    rate_fa = 1e-3

    # (2*15+1)^2 - (2*5+1)^2 = 840 reference cells, rank = 80 % of them
    rates_os = [
        os_cfar_2d(rng.exponential(1.0, size=(128, 256)), guard_cells,
                   training_cells, rate_fa, rank_k=int(0.8 * 840)).mean()
        for _ in range(num_maps)
    ]
    print(f'designed false alarm rate: {rate_fa:.1e}')
    print(f'OS-CFAR, mean of {num_maps} noise maps: {np.mean(rates_os):.2e}')
