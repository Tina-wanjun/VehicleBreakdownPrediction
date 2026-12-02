import pandas as pd

# =========================
# LOAD DATA
# =========================

df = pd.read_csv(
    r"C:\Users\LiWa1\Downloads\dataset_vehicle_breakdown.csv"
)

# =========================
# DATASET OVERVIEW
# =========================

print("===== DATASET INFO =====")
print(df.info())

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== DATASET SHAPE =====")
print(df.shape)

# =========================
# MISSING VALUES
# =========================

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

# =========================
# NUMERICAL SUMMARY
# =========================

print("\n===== DESCRIPTIVE STATISTICS =====")
print(df.describe())

# =========================
# TARGET DISTRIBUTION
# =========================

print("\n===== TARGET VARIABLE =====")
print(df["BREAKDOWN_NEXT_30_DAYS"].value_counts())

# =========================
# DATA TYPES
# =========================

print("\n===== DATA TYPES =====")
print(df.dtypes)

# =========================
# SAMPLE RECORDS
# =========================

print("\n===== FIRST 5 RECORDS =====")
print(df.head())

# =========================
# UNIQUE VALUES
# =========================

print("\n===== VEHICLE TYPES =====")
print(df["VEHICLE_TYPE"].value_counts())

print("\n===== FUEL TYPES =====")
print(df["FUEL_TYPE"].value_counts())