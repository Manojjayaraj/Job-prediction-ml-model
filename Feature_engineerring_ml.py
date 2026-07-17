import pandas as pd
import numpy as np

df = pd.read_csv(r"C:/Users/manoj/Downloads/job_prediction_dataset_final_numeric.csv")


# -------------------------------
# 1. Experience Category
# -------------------------------
def experience_category(x):
    if x == 0:
        return "Fresher"
    elif 1 <= x <= 3:
        return "Junior"
    else:
        return "Senior"

df["experience_category"] = df["years_of_experience"].apply(experience_category)

# -------------------------------
# 2. Academic Performance Bands
# -------------------------------
df["academic_avg"] = df[["ssc_percentage", "hsc_percentage", "degree_percentage"]].mean(axis=1)

def academicperformance_band(x):
    if x >= 75:
        return "High"
    elif x >= 60:
        return "Medium"
    else:
        return "Low"

df["academic_performance_band"] = df["academic_avg"].apply(academicperformance_band)

# -------------------------------
# 3. Skills Match Level
# -------------------------------
def skills_match_level(x):
    if x >= 80:
        return "High"
    elif x >= 50:
        return "Medium"
    else:
        return "Low"

df["skills_match_level"] = df["skills_match_percentage"].apply(skills_match_level)

# -------------------------------
# 4. Interview Performance Category
# -------------------------------
df["interview_avg"] = df[["aptitude_score", "technical_score", "communication_score"]].mean(axis=1)

def interview_performance_category(x):
    if x >= 70:
        return "Excellent"
    elif x >= 50:
        return "Good"
    else:
        return "Needs Improvement"

df["interview_performance_category"] = df["interview_avg"].apply(interview_performance_category)

# -------------------------------
# 5. Placement Probability Score
# -------------------------------
df["placement_probability_score"] = (
    0.4 * df["academic_avg"] +
    0.3 * df["skills_match_percentage"] +
    0.3 * df["interview_avg"]
)

# Normalize to 0–100 scale
df["placement_probability_score"] = (
    (df["placement_probability_score"] - df["placement_probability_score"].min()) /
    (df["placement_probability_score"].max() - df["placement_probability_score"].min())
) * 100

# -------------------------------
# Final Check
# -------------------------------
print(df[[
    "experience_category",
    "academic_performance_band",
    "skills_match_level",
    "interview_performance_category",
    "placement_probability_score"
]].head())

df.to_csv("C:/Users/manoj/Downloads/job_prediction_dataset_final__with_features.csv", index=False)
print("job_prediction_dataset_final__with_features.csv saved successfully.")

multi_classc_cols = [
    "experience_category",
    "academic_performance_band",
    "skills_match_level",
    "interview_performance_category"
]
columns = df.columns
df = pd.get_dummies(df, columns=[c for c in multi_classc_cols if c in df.columns], drop_first=True)
df.to_csv("C:/Users/manoj/Downloads/job_prediction_dataset_final__with_features_encoded.csv", index=False)
print('CSV_saved_successfully')
bool_cols =[
    "experience_category_Junior", "experience_category_Senior",
    "academic_performance_band_Medium", "academic_performance_band_Low",
    "skills_match_level_Medium", "skills_match_level_Low",
    "interview_performance_category_Good", "interview_performance_category_Needs Improvement"
]
for cols in bool_cols:
    if cols in df.columns:
        df[cols]= df[cols].astype(int)
        df.to_csv("C:/Users/manoj/Downloads/job_prediction_dataset_final__with_features_encoded.numeric.csv", index=False)
        print("✅ Boolean columns converted to 0/1 and saved successfully!")

    