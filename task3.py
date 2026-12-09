import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from task2 import compute_breathing_rate

signals = np.load("Data/breathing_signals.npy")
subject_info = pd.read_csv("Data/subject_info.csv")

breathing_rates = []
for i in range(signals.shape[1]):
    rate = compute_breathing_rate(signals[:, i], fs=40)
    breathing_rates.append(rate)

subject_info["breathing_rate"] = breathing_rates

fig, ax = plt.subplots()

ax.scatter(subject_info["age"], subject_info["breathing_rate"])
ax.set_xlabel("Age (years)")
ax.set_ylabel("Breathing rate (breaths per minute)")
ax.set_title("Age vs Breathing Rate")

plt.tight_layout()
plt.show()

# There appears to be a weak negative trend: younger subjects tend to have
# higher breathing rates, while older subjects generally have lower rates.
# However, there is a lot of variation, so age alone does not strongly
# determine breathing rate.