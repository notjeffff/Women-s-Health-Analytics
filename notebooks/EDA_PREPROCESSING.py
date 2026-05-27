# --- PREPROCESSING AND DEATURE ENGINEERING ---

# Load datasets
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

maternal = pd.read_csv("Maternal Health Risk Data Set.csv")
diabetes = pd.read_csv("diabetes.csv")
lifestyle = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")


# Keep only useful columns from each dataset

maternal = maternal[[
    "Age", "SystolicBP", "DiastolicBP", "BS",
    "BodyTemp", "HeartRate", "RiskLevel"
]]

diabetes = diabetes[[
    "Age", "Glucose", "BMI"
]]

lifestyle = lifestyle[[
    "Age", "Sleep Duration", "Stress Level", "Heart Rate"
]]

# 2)Rename columns for consistency
lifestyle.rename(columns={"Heart Rate": "HeartRate"}, inplace=True)

# Add source
maternal["source"] = "maternal"
diabetes["source"] = "diabetes"
lifestyle["source"] = "lifestyle"

# Combine datasets
combined = pd.concat([maternal, diabetes, lifestyle], ignore_index=True)

# ----DATA CLEANING-----

# 1)Remove duplicates
combined.drop_duplicates(inplace=True)

# 2)Keep only females if present
if "Gender" in combined.columns:
    combined = combined[(combined["Gender"] == "Female") | (combined["Gender"].isna())]

# 3)Handle missing values ONLY for useful columns
num_cols = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp",
            "HeartRate", "Glucose", "BMI", "Sleep Duration", "Stress Level"]

for col in num_cols:
    if col in combined.columns:
        combined[col] = combined[col].fillna(combined[col].mean())

# 4)Encode RiskLevel
combined["RiskLevel"] = combined["RiskLevel"].astype(str)

combined["RiskLevel_Num"] = combined["RiskLevel"].str.lower().map({
    "low risk": 0,
    "mid risk": 1,
    "medium risk": 1,
    "high risk": 2
})

# ----STATISTICAL ANALYSIS----


print("AGE")
print(combined["Age"].describe())
print("Mode:", combined["Age"].mode()[0])
print()

print("HEART RATE")
print(combined["HeartRate"].describe())
print("Mode:", combined["HeartRate"].mode()[0])
print()

print("BMI")
print(combined["BMI"].describe())
print("Mode:", combined["BMI"].mode()[0])
print()

print("GLUCOSE")
print(combined["Glucose"].describe())
print("Mode:", combined["Glucose"].mode()[0])



# ----Feature Engineering----
combined["HealthScore"] = (
    combined["BMI"] * 0.3 +
    combined["Glucose"] * 0.3 +
    combined["SystolicBP"] * 0.2 +
    combined["HeartRate"] * 0.2
)

# ----VISUALIZATION----

# 1 Risk Distribution
plt.figure()
sns.countplot(x="RiskLevel_Num", data=combined)
plt.title("Distribution of Maternal Risk Levels")
plt.show()

# 2 Blood Pressure vs Risk
plt.figure()
sns.boxplot(x="RiskLevel_Num", y="SystolicBP", data=combined)
plt.title("Blood Pressure vs Maternal Risk")
plt.show()

# 3 Age vs Risk
plt.figure()
sns.boxplot(x="RiskLevel_Num", y="Age", data=combined)
plt.title("Age vs Maternal Risk")
plt.show()

# 4 Blood Sugar vs Risk
if "BS" in combined.columns:
    plt.figure()
    sns.boxplot(x="RiskLevel_Num", y="BS", data=combined)
    plt.title("Blood Sugar vs Maternal Risk")
    plt.show()

# 5 BMI Distribution
plt.figure()
sns.histplot(combined["BMI"], kde=True)
plt.title("BMI Distribution")
plt.show()

# 6 HealthScore vs Risk
plt.figure()
sns.boxplot(x="RiskLevel_Num", y="HealthScore", data=combined)
plt.title("HealthScore vs Risk Level")
plt.show()

# Final cleaning
combined = combined.dropna(subset=["RiskLevel_Num"])

# Save
combined.to_csv("combined_womens_health.csv", index=False)
files.download("combined_womens_health.csv")
print("Dataset cleaned and saved successfully")
