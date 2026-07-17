import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
#encoding the categorical variables
df = pd.read_csv("C:/Users/manoj/Downloads/job_prediction_dataset_cleaned.csv")
col = df.columns

#Correcting inconsistent categorical labels

df["gender"] = df["gender"].str.strip().str.title()  # Male/Female
df["degree_specialization"] = df["degree_specialization"].str.strip().str.title()
df["internship_experience"] = df["internship_experience"].str.strip().str.title()
df["career_switch_willingness"] = df["career_switch_willingness"].str.strip().str.title()
df["relevant_experience"] = df["relevant_experience"].str.strip().str.title()
df["company_tier"] = df["company_tier"].str.strip().str.title()
df["job_role_match"] = df["job_role_match"].str.strip().str.title()
df["competition_level"] = df["competition_level"].str.strip().str.title()
df["bond_requirement"] = df["bond_requirement"].str.strip().str.title()
df["layoff_history"] = df["layoff_history"].str.strip().str.title()
df["relocation_willingness"] = df["relocation_willingness"].str.strip().str.title()
df["status"] = df["status"].str.strip().str.title()

#Encoding categorical variables (Label / One-Hot Encoding)

label_cols = {
    "gender": {"Male": 1, "Female": 0},
    "internship_experience": {"Yes": 1, "No": 0},
    "career_switch_willingness": {"Willing": 1, "Not Willing": 0},
    "relevant_experience": {"Relevant": 1, "Not Relevant": 0},
    "job_role_match": {"Matched": 1, "Not Matched": 0},
    "bond_requirement": {"Required": 1, "Not Required": 0},
    "layoff_history": {"Yes": 1, "No": 0},
    "relocation_willingness": {"Willing": 1, "Not Willing": 0},
    "status": {"Placed": 1, "Not Placed": 0}
}

for col, mapping in label_cols.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)

# -------------------------------
# 2. One-Hot Encoding for Multi-Class Columns
# -------------------------------
multi_class_cols = ["company_tier", "competition_level", "degree_specialization"]

df = pd.get_dummies(df, columns=[c for c in multi_class_cols if c in df.columns], drop_first=True)

# -------------------------------
# 3. Check results
# -------------------------------
print("Final encoded dataset shape:", df.shape)
print(df.head())

# Ensuring logical consistency across features
import pandas as pd

# Assume df is your DataFrame

# 1. Age vs Experience
df["consistency_age_exp"] = (df["years_of_experience"] > df["age_years"] - 18)

# 2. Percentages valid
df["consistency_percentages"] = (
    (df["ssc_percentage"].between(0,100)) &
    (df["hsc_percentage"].between(0,100)) &
    (df["degree_percentage"].between(0,100))
)

# 3. Internship vs Experience
df["consistency_internship"] = (
    (df["internship_experience"] == 1) & (df["years_of_experience"] == 0)
)

# 4. Career switch vs Relevant experience
df["consistency_career_switch"] = (
    (df["career_switch_willingness"] == 0) & (df["relevant_experience"] == 0)
)

# 5. Previous vs Expected CTC
df["consistency_ctc"] = (df["expected_ctc_lpa"] < df["previous_ctc_lpa"])

# 6. Job role match vs Skills match %
df["consistency_job_skills"] = (
    (df["job_role_match"] == 1) & (df["skills_match_percentage"] < 50)
)

# 7. Layoff vs Employment gap
df["consistency_layoff_gap"] = (
    (df["layoff_history"] == 1) & (df["employment_gap_months"] == 0)
)

# 8. Status vs Aptitude/Communication
df["consistency_status_scores"] = (
    (df["status"] == 1) & ((df["aptitude_score"] < 40) | (df["communication_score"] < 40))
)

# -------------------------------
# Review inconsistent rows
# -------------------------------
inconsistent_rows = df[
    (df["consistency_age_exp"]) |
    (~df["consistency_percentages"]) |
    (df["consistency_internship"]) |
    (df["consistency_career_switch"]) |
    (df["consistency_ctc"]) |
    (df["consistency_job_skills"]) |
    (df["consistency_layoff_gap"]) |
    (df["consistency_status_scores"])
]

print("Number of inconsistent rows:", inconsistent_rows.shape[0])
print(inconsistent_rows.head())
# Final check
# List of boolean columns
bool_cols = [
    "company_tier_Tier 2", "company_tier_Tier 3",
    "competition_level_Low", "competition_level_Medium",
    "degree_specialization_Electronics", "degree_specialization_Information Technology",
    "degree_specialization_Mechanical", "degree_specialization_Others",
    "consistency_age_exp", "consistency_percentages", "consistency_internship",
    "consistency_career_switch", "consistency_ctc", "consistency_job_skills",
    "consistency_layoff_gap", "consistency_status_scores"
]

# Convert True/False → 1/0
for col in bool_cols:
    if col in df.columns:
        df[col] = df[col].astype(int)

# Save updated dataset
df.to_csv("C:/Users/manoj/Downloads/job_prediction_dataset_final_numeric.csv", index=False)

print("✅ Boolean columns converted to 0/1 and saved successfully!")

