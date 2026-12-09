import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

signals = np.load("Data/breathing_signals.npy")
subject_info = pd.read_csv("Data/subject_info.csv")

fs = 40
time = np.arange(signals.shape[0]) / fs

np.random.seed(42)
selected = np.random.choice(100, size=3, replace=False)
colors = ["blue", "orange", "green"]
line_styles = ["-", "--", ":"]

fig, ax = plt.subplots(nrows=3, ncols=1, figsize=(10, 9))

for i in range(3):
    idx = selected[i]
    subject_id = subject_info.loc[idx, "subject_id"]
    age = subject_info.loc[idx, "age"]

    ax[i].plot(time, signals[:, idx], color=colors[i],
           linestyle=line_styles[i], linewidth=1.5)
    ax[i].set_xlabel("Time (s)", fontsize=11)
    ax[i].set_ylabel("Breathing signal", fontsize=11)
    ax[i].set_title(f"{subject_id} — Age {age}", fontsize=13)

plt.tight_layout()
plt.show()

ages = subject_info["age"]

fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(14, 4))

ax[0].plot(ages)
ax[0].set_xlabel("Subject Index", fontsize=11)
ax[0].set_ylabel("Age (years)", fontsize=11)
ax[0].set_title("Age Distribution — Line Plot", fontsize=13)

ax[1].boxplot(ages)
ax[1].set_xlabel("All Subjects", fontsize=11)
ax[1].set_ylabel("Age (years)", fontsize=11)
ax[1].set_title("Age Distribution — Boxplot", fontsize=13)

ax[2].hist(ages, bins=12)
ax[2].set_xlabel("Age (years)", fontsize=11)
ax[2].set_ylabel("Frequency", fontsize=11)
ax[2].set_title("Age Distribution — Histogram", fontsize=13)

plt.tight_layout()
plt.show()

# The histogram best represents the age distribution because it shows how many
# subjects fall into each age range and the overall shape of the data.
# The line plot just shows individual ages in order, and the boxplot only shows
# summary statistics without showing the full distribution.
