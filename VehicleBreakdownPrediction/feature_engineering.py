import pandas as pd

print("===== START FEATURE ENGINEERING =====")

# ==========================================
# Load Dataset
# ==========================================
df = pd.read_csv(
    "Database/dataset_vehicle_breakdown_cleaned.csv"
)

print("Original Shape:", df.shape)

# ==========================================
# Data Cleaning
# ==========================================

# Fix invalid vehicle ages
df.loc[df["VEHICLE_AGE_YEARS"] < 0, "VEHICLE_AGE_YEARS"] = 0

# Fill missing values
df["ODOMETER_KM"] = df["ODOMETER_KM"].fillna(
    df["ODOMETER_KM"].median()
)

df["LAST_BREAKDOWN_DAYS_AGO"] = (
    df["LAST_BREAKDOWN_DAYS_AGO"]
    .fillna(df["LAST_BREAKDOWN_DAYS_AGO"].median())
)

# ==========================================
# Date Features
# ==========================================

df["LAST_SERVICE_DATE"] = pd.to_datetime(
    df["LAST_SERVICE_DATE"],
    errors="coerce"
)

reference_date = df["LAST_SERVICE_DATE"].max()

df["DAYS_SINCE_SERVICE"] = (
    reference_date - df["LAST_SERVICE_DATE"]
).dt.days

# ==========================================
# Feature 1 - KM Per Year
# ==========================================

df["KM_PER_YEAR"] = (
    df["ODOMETER_KM"]
    /
    (df["VEHICLE_AGE_YEARS"] + 1)
)

# ==========================================
# Feature 2 - High Mileage
# ==========================================

df["HIGH_MILEAGE"] = (
    df["ODOMETER_KM"] > 150000
).astype(int)

# ==========================================
# Feature 3 - Aggressive Driver
# ==========================================

df["AGGRESSIVE_DRIVER"] = (
    df["DRIVER_SCORE"] < 60
).astype(int)

# ==========================================
# Feature 4 - High Speed
# ==========================================

df["HIGH_SPEED"] = (
    df["AVG_SPEED_KMH"] > 100
).astype(int)

# ==========================================
# Feature 5 - High Temperature
# ==========================================

df["HIGH_TEMP"] = (
    df["ENGINE_TEMP"] > 100
).astype(int)

# ==========================================
# Feature 6 - Maintenance Cost Per Year
# ==========================================

df["MAINT_COST_PER_YEAR"] = (
    df["MAINTENANCE_COST_12M"]
    /
    (df["VEHICLE_AGE_YEARS"] + 1)
)

# ==========================================
# Feature 7 - Recent Breakdown
# ==========================================

df["RECENT_BREAKDOWN"] = (
    df["LAST_BREAKDOWN_DAYS_AGO"] < 90
).astype(int)

# ==========================================
# Feature 8 - Old Vehicle
# ==========================================

df["OLD_VEHICLE"] = (
    df["VEHICLE_AGE_YEARS"] >= 8
).astype(int)

# ==========================================
# Feature 9 - Age Mileage Risk
# ==========================================

df["AGE_MILEAGE_RISK"] = (
    df["VEHICLE_AGE_YEARS"]
    * df["ODOMETER_KM"]
)

# ==========================================
# Feature 10 - Temperature Driver Risk
# ==========================================

df["TEMP_DRIVER_RISK"] = (
    df["ENGINE_TEMP"]
    * (100 - df["DRIVER_SCORE"])
)

# ==========================================
# Feature 11 - Service Overdue
# ==========================================

df["SERVICE_OVERDUE"] = (
    df["DAYS_SINCE_SERVICE"] > 180
).astype(int)

# ==========================================
# Standardize Categories
# ==========================================

df["VEHICLE_TYPE"] = (
    df["VEHICLE_TYPE"]
    .str.strip()
    .str.upper()
)

df["FUEL_TYPE"] = (
    df["FUEL_TYPE"]
    .str.strip()
    .str.upper()
)

# ==========================================
# One-Hot Encoding
# ==========================================

df = pd.get_dummies(
    df,
    columns=["VEHICLE_TYPE", "FUEL_TYPE"],
    drop_first=True
)

# ==========================================
# Remove Unnecessary Columns
# ==========================================

df = df.drop(
    columns=[
        "VEHICLE_ID",
        "LAST_SERVICE_DATE"
    ]
)

# ==========================================
# Correlation with Target
# ==========================================

corr = df.corr(numeric_only=True)

target_corr = (
    corr["BREAKDOWN_NEXT_30_DAYS"]
    .sort_values(ascending=False)
)

print("\n===== CORRELATION WITH TARGET =====")
print(target_corr.head(15))

# ==========================================
# Save Dataset
# ==========================================

output_file = (
    "Database/dataset_vehicle_breakdown_feature_engineered.csv"
)

df.to_csv(
    output_file,
    index=False
)

print("\n===== COMPLETE =====")
print("Final Shape:", df.shape)
print("Saved:", output_file)