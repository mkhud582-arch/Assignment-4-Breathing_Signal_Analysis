import numpy as np

def compute_breathing_rate(signal, fs = 40):
       
    # Find Local Maxima/Intervals in the 1D NumPy Array
    peaks = []

    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1]:
            peaks.append(i)



            
    # Check whether at least two peaks were detected
    if len(peaks) < 2:
        return np.nan
    
    # Compute intervals/difference between consecutive peaks/maxima
    intervals = np.diff(peaks)

    # Convert Sample Intervals to Seconds 
    interval_seconds = intervals / fs 

    # Calculate Average Breathing Duration
    avg_duration = interval_seconds.mean()

    # Convert Average Breathing Duration to Breaths per Minute 
    breathing_rate = 60 / avg_duration

    # Return the Breathing Rate variable 
    return breathing_rate


