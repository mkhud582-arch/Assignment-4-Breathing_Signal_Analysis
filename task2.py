import numpy as np


def compute_breathing_rate(signal, fs=40):

    # Validate the Input Signal
    signal = np.asarray(signal)

    if signal.ndim != 1:
        raise ValueError("Signal must be a one-dimensional array.")

    if not np.issubdtype(signal.dtype, np.number):
        raise TypeError("Signal must contain numerical values.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal must contain only finite values.")

    # Validate the Sampling Frequency
    if not np.isscalar(fs) or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be a positive number.")

    # Find Local Maxima Using NumPy Boolean Indexing
    peaks = np.where(
        (signal[1:-1] > signal[:-2]) &
        (signal[1:-1] > signal[2:])
    )[0] + 1

    # Check Whether at Least Two Peaks Were Detected
    if len(peaks) < 2:
        return np.nan

    # Compute Intervals Between Consecutive Peaks
    intervals = np.diff(peaks)

    # Convert Sample Intervals to Seconds
    interval_seconds = intervals / fs

    # Calculate Average Breathing Duration
    avg_duration = interval_seconds.mean()

    # Convert Average Breathing Duration to Breaths per Minute
    breathing_rate = 60 / avg_duration

    # Return the Breathing Rate
    return breathing_rate

