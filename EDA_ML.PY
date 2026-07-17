import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("C:/Users/manoj/Downloads/job_prediction_dataset_final__with_features.csv")
col = df.columns
#Interview score vs job acceptance
sns.scatterplot(x ="interview_avg", y = "status", data = df, alpha = 0.6)
plt.title("Interview score vs job acceptance")
plt.xlabel("Interview score")
plt.ylabel("Job acceptance (0 = no, 1 = yes)")
plt.show()

#Skills match percentage impact on placement
sns.boxplot(x = "status", y = "skills_match_percentage", data = df)
plt.title("Skills match percentage impact on placement")
plt.xlabel("Job acceptance_status")
plt.ylabel("Skills match percentage")
plt.show()

#Company tier vs acceptance rate
def decode_tier(row):
    if row['company_tier_Tier 2'] == 1:
        return 'Tier 2'
    elif row['company_tier_Tier 3'] == 1:
        return 'Tier 3'
    else:
        return 'Tier 1'   # when both Tier 2 and Tier 3 are 0
df['company_tier'] = df.apply(decode_tier, axis=1)

# Bar chart: Company Tier vs Acceptance Rate
sns.barplot(x="company_tier", y="status", data=df, estimator=lambda x: np.mean(x))
plt.title("Company Tier vs Acceptance Rate")
plt.xlabel("Company Tier")
plt.ylabel("Acceptance Rate")
plt.show()

#Experience vs placement probability
sns.scatterplot(x = "years_of_experience", y = "placement_probability_score", hue = "status", data = df, alpha = 0.6    )
plt.title("Experience vs placement probability")
plt.xlabel("Years of Experience")
plt.ylabel("Placement Probability Score")   
plt.show()

#Competition level vs job acceptance
def decode_competition(row):
    if row["competition_level_Low"] ==1:
        return "Low"
    elif row["competition_level_Medium"] == 1:
        return "Medium"
    else:
        return "High"
df["competition_level"] = df.apply(decode_competition, axis=1)

sns.barplot(x="competition_level", y="status", data=df, estimator=np.mean)
plt.title("Competition Level vs Job Acceptance")
plt.xlabel("Competition Level")
plt.ylabel("Acceptance Rate")
plt.show()

#Correlation analysis among numeric features
# Select numeric columns


# Compute correlation matrix
selected_cols = ["age_years","ssc_percentage","hsc_percentage","degree_percentage","technical_score","aptitude_score",
                 "communication_score", "skills_match_percentage", "certifications_count","previous_ctc_lpa","expected_ctc_lpa",
                 "years_of_experience","notice_period_days","employment_gap_months","academic_avg","interview_avg","placement_probability_score"]

numeric_df = df[selected_cols]
corr_matrix = numeric_df.corr()
# Increase figure size
plt.figure(figsize=(16,10))   # wider and taller canvas

sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=1.0)

plt.title("Correlation Analysis among Numeric Features", fontsize=16)
plt.show()

#Analyst_Tasks
#Academic scores vs placement outcome
import seaborn as sns
import matplotlib.pyplot as plt

# Box Plot for SSC/HSC/Degree scores vs status
for col in ["ssc_percentage", "hsc_percentage", "degree_percentage"]:
    plt.figure(figsize=(6,4))
    sns.boxplot(x="status", y=col, data=df)
    plt.title(f"{col} vs Placement Outcome")
    plt.xlabel("Placement Status (0=Not Placed, 1=Placed)")
    plt.ylabel(col)
    plt.show()

# Grouped Bar Chart (average scores by status)
avg_scores = df.groupby("status")[["ssc_percentage","hsc_percentage","degree_percentage"]].mean().reset_index()
avg_scores.plot(x="status", kind="bar", figsize=(6,4))
plt.title("Average Academic Scores by Placement Status")
plt.xlabel("Placement Status")
plt.ylabel("Average Score")
plt.show()


