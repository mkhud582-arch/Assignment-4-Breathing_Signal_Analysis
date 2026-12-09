import matplotlib.pyplot as plt
import task2 
import numpy as np 
import pandas as pd 


# Apply the Breathing Rate Calculation Function for each of the 100 Subjects

# Load the Necessary Files
breathing_signals = np.load("Data/breathing_signals.npy")
subject_info = pd.read_csv("Data/subject_info.csv")


# Create a List, Loop through it, and append the Calculated Breathing Rates for Each Subject
subject_list = []
for i in range(100):
    subject_list.append(task2.compute_breathing_rate(breathing_signals[:, i]))

print()
print(f"Amount of Subjects in the Calculated Breathing Rates List: {len(subject_list)}")

print()
print(subject_info.head())
print()

# Add Breathing Rate to the DataFrame 
subject_info["breathing_rate"] = subject_list
print(subject_info.head())

# Create a Scatter Plot With Age (x-axis) and Breathing Rate (y-axis)
plt.scatter(subject_info["age"], subject_info["breathing_rate"])
plt.xlabel("Age (Years)")
plt.ylabel("Breathing Rate (breaths per minute)")
plt.title("Breathing Rate vs. Age")
plt.show()

# Briefly Interpret this Plot in a Few Sentences
print("\nTask 3 Interpretation:\n")
print("There is a clear negative relationship between age and breathing rate. As an individual's\n"
    "age increases, their breathing rate tends to decrease. Conversely, younger individuals tend to\n" 
    "have higher breathing rates compared to older individuals. The scatter plot shows a strong\n"
    "negative correlation between age and breathing rate.\n")

