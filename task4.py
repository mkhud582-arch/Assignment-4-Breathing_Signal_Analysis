# Imports the Required Libraries and Modules

import pandas as pd
import numpy as np
from task2 import compute_breathing_rate


# Load required CSV files

df_subject_info = pd.read_csv("Data/subject_info.csv")
df_appointments = pd.read_csv("Data/appointments.csv")
df_doctors = pd.read_csv("Data/doctors.csv")
df_events = pd.read_csv("Data/events.csv")
signals = np.load("Data/breathing_signals.npy")

# Task 4A: Check for duplicates

# Identify Duplicates
duplicate_subjects = df_subject_info[
    df_subject_info.duplicated(
        ["first_name", "last_name", "gender", "age"],
        keep = False
    )
]

print("\nDuplicate Subject Information Rows:\n")
print(duplicate_subjects)

duplicate_ids = duplicate_subjects["subject_id"].tolist()
print(f"\nSubject {' and '.join(duplicate_ids)} were duplicates\n")

# Remove Duplicates
df_clean = df_subject_info.drop_duplicates(subset=["first_name", "last_name", "gender",
"age"])

print(f"\nOriginal Number of Subjects: {len(df_subject_info)}\n")
print(f"\nNumber of Subjects after Removing Duplicates: {len(df_clean)}\n")
print(f"\nNumber of Duplicate Rows Removed: {len(df_subject_info) - len(df_clean)}\n")

# Check Breathing Rate of Duplicated Subjects
breathing_rates = []

for i in range(signals.shape[1]):
    rate = compute_breathing_rate(signals[:, i])
    breathing_rates.append(rate)

df_subject_info["breathing_rate"] = breathing_rates

duplicate_subjects_with_breathing_rate = df_subject_info[
    df_subject_info.duplicated(
        ["first_name", "last_name", "gender", "age"],
        keep= False
    )

]

print("\nDuplicate Rows with Breathing Rate:\n")
print(
    duplicate_subjects_with_breathing_rate[
    ["subject_id", "breathing_rate"]
])

# Interpretation:
if duplicate_subjects_with_breathing_rate.empty:
    print("\nNo duplicate subjects were identified based on the selected demographic columns.\n")
else:
    duplicate_ids = duplicate_subjects_with_breathing_rate["subject_id"].tolist()
    print("\nDuplicate subjects identified:", ", ".join(duplicate_ids))

    duplicate_groups = duplicate_subjects_with_breathing_rate.groupby(
        ["first_name", "last_name", "gender", "age"]
    )
    for _, group in duplicate_groups:
        rates = group["breathing_rate"].dropna().to_numpy()
        if len(rates) > 1 and np.allclose(rates, rates[0]):
            print("These subjects have matching calculated breathing rates:",
                  round(rates[0], 5), "breaths/min.")
        else:
            print("These subjects have different or unavailable calculated breathing rates.")
    print("\nThe demographic fields above meet the assignment's duplicate criteria.\n")


# Task 4B: Queries

# Task 4B.1: Average appointment duration by hospital

# Inspect Columns
print("\nAppointments DataFrame:\n")
print(df_appointments.head())
print(df_appointments.columns)

print("\nDoctors DataFrame:\n")
print(df_doctors.head())
print(df_doctors.columns)

print("\nEvents DataFrame:\n")
print(df_events.head())
print(df_events.columns)


# Merge DataFrames
appointment_id_merge = pd.merge(
    df_appointments,
    df_events,
    on="appointment_id",
    how="left")
print("\nMerged Appointment and Events DataFrames:\n")
print(appointment_id_merge)

doctor_id_merge = pd.merge(
    df_doctors,
    df_appointments,
    left_on="id",
    right_on="attending_doctor_id",
    how="inner")
print("\nMerged Appointment and Doctors DataFrames:\n")
print(doctor_id_merge)

# Convert the strings in the Time Column to DateTime Data Types
appointment_id_merge["time"]= pd.to_datetime(appointment_id_merge["time"])
print("\nCorrected Datetime Appointments Events:\n")
print(appointment_id_merge)


# Pivot the Events
pivot_data_frame = appointment_id_merge.pivot(
    index= "appointment_id",
    columns= "event",
    values= "time"

)

print("\nPivoted DataFrame:\n")
print(pivot_data_frame)

# Check for Missing Timestamps
print("\nMissing Appointment Data:\n")
print(pivot_data_frame.isna().sum())

# Calculate Appointment Duration
appointment_duration = pivot_data_frame["check-out"] - pivot_data_frame["check-in"]
print(appointment_duration.head())

# Convert to Minutes and Make a Minutes Column
pivot_data_frame["duration_minutes"] = appointment_duration.dt.total_seconds() / 60
print(pivot_data_frame.head())

# Connect Appointment Durations to Hospitals
appointment_hospital_data = pd.merge(pivot_data_frame, doctor_id_merge, on="appointment_id", how="left")
print("\nCombined Appointment Durations to Hospitals\n")
print(appointment_hospital_data.head())

# Calculate Average Appointment Duration by Hospital
average_appointment_duration = appointment_hospital_data.groupby("hospital")["duration_minutes"].mean()
print("\nAverage Appointment Duration by Hospital:\n")
print(round(average_appointment_duration, 2))

# Interpretation
if not average_appointment_duration.dropna().empty:
    most_efficient_hospital = average_appointment_duration.idxmin()
    shortest_average_duration = average_appointment_duration.min()
    print(f"\n{most_efficient_hospital} has the shortest average appointment duration "
          f"at {shortest_average_duration:.2f} minutes.")
else:
    print("\nAverage appointment durations could not be calculated for any hospital.")

# Task 4B.2: Identify subjects without appointment records

# Merge Subject Information with Appointments
df_subjects_appointments_merge = pd.merge(df_subject_info, df_appointments, on="subject_id", how="left", indicator=True)
print("\nMerged Subjects and Appointments Merge:\n")
print(df_subjects_appointments_merge)

# Idenify the Subjects with the Missing Appointment Data
missing_appointments = df_subjects_appointments_merge[
    df_subjects_appointments_merge["_merge"] == "left_only"
]

print(missing_appointments[["subject_id", "first_name", "last_name"]])

print(f"\nNumber of subjects missing appointments: {len(missing_appointments)}")
print(f"\nThere are {len(missing_appointments)} subjects without corresponding appointment records.")

# Task 4B.3: Doctor with most and least appointment time (min)

# Group DataFrame by Doctor's Name

total_time_doctor_df = appointment_hospital_data.groupby("name")["duration_minutes"].sum()


# Verify Actual Totals

print("Doctor with Largest Time:", total_time_doctor_df.max())
print("Doctor with Shortest Time:", total_time_doctor_df.min())

# Report which Doctor Spend the Most and Least Time in Appointments

print(f"\nTotal Time Doctor DataFrame:\n")
print(total_time_doctor_df)

print(f"\nDoctor Who Spent the Most Time in Appointments: {total_time_doctor_df.idxmax()}")

print(f"\nDoctor who Spent the Least Time in Appointments: {total_time_doctor_df.idxmin()}\n")

# Task 4B.4: Correlation analysis

# Merge Subject Information and Appointment Hospital Data DataFrames
subject_appointment_merge = pd.merge(
    df_subject_info,
    appointment_hospital_data,
    on = "subject_id",
    how = "inner"
)

# Display the Subject Identity, Age, Gender, and Duration they spend
print("\nSubject and Appointment DataFrames Merge:\n")
print(subject_appointment_merge[
    ["subject_id", "age", "gender", "duration_minutes"
]])

# Calculate the Correlation between Age and Appontment Length
calculate_corr_age_appointment_length = subject_appointment_merge["age"].corr(
    subject_appointment_merge["duration_minutes"]
)

# Display the Correlation between Age and Appointment Length
print("\nPearson Correlation Coefficient Value between Age and Appointment Length:\n")
print(round(calculate_corr_age_appointment_length, 6))

# Interpret the Statistic
print("\nStatistical Interpretation:")
print(f"\nThe correlation between age and appointment length is approximately {round(calculate_corr_age_appointment_length, 6)}.")
if pd.isna(calculate_corr_age_appointment_length):
    print("The correlation between age and appointment length could not be determined.")
else:
    age_corr_strength = (
        "negligible" if abs(calculate_corr_age_appointment_length) < 0.1 else
        "weak" if abs(calculate_corr_age_appointment_length) < 0.3 else
        "moderate" if abs(calculate_corr_age_appointment_length) < 0.5 else
        "strong"
    )
    age_corr_direction = (
        "positive" if calculate_corr_age_appointment_length > 0 else
        "negative" if calculate_corr_age_appointment_length < 0 else
        "no"
    )
    if age_corr_direction == "no":
        print(f"This indicates {age_corr_strength} or no linear relationship between age and appointment length.")
    else:
        print(f"This indicates a {age_corr_strength} {age_corr_direction} correlation between age and appointment length.")
print()

# Calculate the Correlation between Gender and Appointment Length

# Get the Counts of Each Gender Group
counted_gender_column = subject_appointment_merge["gender"].value_counts()
print("\nNumerically Counted Gender Column:\n")
print(counted_gender_column)

# Encode the Gender Column Numerically and Create a Gender Encoded Column
subject_appointment_merge["gender_encoded"] = (
    subject_appointment_merge["gender"].map({
        "Female": 0,
        "Male": 1
    })
)

# Display the Numerical Gender Encoded Column
print("\nNumerically Encoded Gender Column:\n")
print(subject_appointment_merge[["gender", "gender_encoded"]].head())

# Perform the Point-Biserial Correlation using Pearson's Correlation Method
calculate_corr_gender_appointment_length = subject_appointment_merge["gender_encoded"].corr(
    subject_appointment_merge["duration_minutes"]
)

# Display the Correlation between Gender and Appointment Length
print("\nPoint-Biserial Correlation Coefficient Value between Gender and Appointment Length:\n")
print(round(calculate_corr_gender_appointment_length, 6))

# Interpret the Statistic
print("\nStatistical Interpretation:")
print(f"\nThe correlation between gender and appointment length is approximately {round(calculate_corr_gender_appointment_length, 6)}.")

if pd.isna(calculate_corr_gender_appointment_length):
    print("The correlation between gender and appointment length could not be determined.")
else:
    gender_corr_strength = (
        "negligible" if abs(calculate_corr_gender_appointment_length) < 0.1 else
        "weak" if abs(calculate_corr_gender_appointment_length) < 0.3 else
        "moderate" if abs(calculate_corr_gender_appointment_length) < 0.5 else
        "strong"
    )
    gender_corr_direction = (
        "positive" if calculate_corr_gender_appointment_length > 0 else
        "negative" if calculate_corr_gender_appointment_length < 0 else
        "no"
    )
    if gender_corr_direction == "no":
        print(f"This indicates {gender_corr_strength} or no linear association between gender and appointment length.")
    else:
        print(f"This indicates a {gender_corr_strength} {gender_corr_direction} association between gender and appointment length.")
print()
