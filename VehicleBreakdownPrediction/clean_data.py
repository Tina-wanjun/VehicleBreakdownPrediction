import pandas as pd
import numpy as np

# =========================
# LOAD DATA
# =========================

df = pd.read_csv(
    r"C:\Users\LiWa1\Downloads\dataset_vehicle_breakdown.csv"
)

# =========================
# DATA UNDERSTANDING
# =========================

print("===== INFO =====")
print(df.info())

print("\n===== COLUMNS =====")
print(df.columns.tolist())

print("\n===== SHAPE =====")
print(df.shape)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DESCRIBE =====")
print(df.describe())

print("\n===== TARGET DISTRIBUTION =====")
print(df["BREAKDOWN_NEXT_30_DAYS"].value_counts())

print("\n===== INVALID VALUE CHECKS =====")
print("Negative ODOMETER_KM:",
      (df["ODOMETER_KM"] < 0).sum())

print("Negative ENGINE_TEMP:",
      (df["ENGINE_TEMP"] < 0).sum())

print("Negative AVG_SPEED_KMH:",
      (df["AVG_SPEED_KMH"] < 0).sum())

print("\n===== NUMERIC SUMMARY =====")
print(df[
    [
        "ODOMETER_KM",
        "ENGINE_TEMP",
        "AVG_SPEED_KMH",
        "DRIVER_SCORE"
    ]
].describe())

# =========================
# DATA CLEANING
# =========================

print("\n===== START CLEANING =====")

# 1. Fix invalid vehicle ages

df.loc[
    df["VEHICLE_AGE_YEARS"] < 0,
    "VEHICLE_AGE_YEARS"
] = np.nan

# 2. Fix invalid speeds

df.loc[
    df["AVG_SPEED_KMH"] < 0,
    "AVG_SPEED_KMH"
] = np.nan

# 3. Fill missing values

df["VEHICLE_AGE_YEARS"] = df[
    "VEHICLE_AGE_YEARS"
].fillna(
    df["VEHICLE_AGE_YEARS"].median()
)

df["ODOMETER_KM"] = df[
    "ODOMETER_KM"
].fillna(
    df["ODOMETER_KM"].median()
)

df["LAST_BREAKDOWN_DAYS_AGO"] = df[
    "LAST_BREAKDOWN_DAYS_AGO"
].fillna(
    df["LAST_BREAKDOWN_DAYS_AGO"].median()
)

df["AVG_SPEED_KMH"] = df[
    "AVG_SPEED_KMH"
].fillna(
    df["AVG_SPEED_KMH"].median()
)

# 4. Convert date

df["LAST_SERVICE_DATE"] = pd.to_datetime(
    df["LAST_SERVICE_DATE"],
    format="mixed",
    errors="coerce"
)
print("Invalid dates:")
print(df["LAST_SERVICE_DATE"].isna().sum())

# =========================
# VALIDATION AFTER CLEANING
# =========================

print("\n===== AFTER CLEANING =====")

print(df.isnull().sum())

print("\nMinimum Vehicle Age:")
print(df["VEHICLE_AGE_YEARS"].min())

print("\nMinimum Speed:")
print(df["AVG_SPEED_KMH"].min())

print("\nData Types:")
print(df.dtypes)

# =========================
# SAVE CLEANED DATA
# =========================

df.to_csv(
    "vehicle_breakdown_cleaned.csv",
    index=False
)

print("\nCleaned dataset saved successfully.")