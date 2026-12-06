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
print("\nSUBJ_011 and SUBJ_026 have identical demographic information")
print("and identical calculated breathing rates (16.82243 breaths/min).")
print("\nTherefore, they satisfy the assignment's criteria for true duplicates.\n")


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
print("\nThe 4077th Mobile Army Surgical Hospital processes appointments most efficiently in terms of average appointment duration, with an average of 57.32 minutes.\n"
        "\nThis is the shortest average appointment duration among the three hospitals.")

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
print("\nThere are 4 subjects without corresponding appointment records.")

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
print("This tells us that there is an extremely weak negative correlation between age and appointment length.")
print("This also suggests that age has almost no linear relationship with appointment length.\n")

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
print("This tells us that there is an extremely weak negative correlation between gender and appointment length.")
print("This also suggests that gender has almost no linear relationship with appointment length.\n")
