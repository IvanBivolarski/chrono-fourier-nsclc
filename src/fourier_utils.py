import numpy as np
import pandas as pd
from scipy.fft import fft, fftfreq

def compute_fourier_spectrum(timepoints, values):
    """
    Compute discrete Fourier transform for a 1D time-series.

    Parameters
    ----------
    timepoints : array-like
        Time coordinates (e.g., cycle index or days since baseline).
    values : array-like
        Normalized signal values (e.g., z-scored NLR).

    Returns
    -------
    freqs : np.ndarray
        Fourier frequencies.
    amplitudes : np.ndarray
        Magnitude of the Fourier coefficients.
    phases : np.ndarray
        Phase angles (in radians).
    """
    timepoints = np.asarray(timepoints)
    values = np.asarray(values)

    # Remove NaNs
    mask = ~np.isnan(values)
    values = values[mask]
    timepoints = timepoints[mask]

    n = len(values)
    if n < 2:
        raise ValueError("Need at least 2 points for FFT.")

    # Assume uniform sampling
    dt = np.mean(np.diff(timepoints))
    yf = fft(values)
    xf = fftfreq(n, d=dt)

    amplitudes = np.abs(yf) / n
    phases = np.angle(yf)

    return xf, amplitudes, phases
