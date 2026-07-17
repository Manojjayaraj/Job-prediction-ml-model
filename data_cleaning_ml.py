import pandas as pd
df = pd.read_csv(r"C:/Users/manoj/Downloads/HR_Job_Placement_Dataset.csv")
null_values = df.isnull().sum()
print(null_values)
rows = df.shape[0]
columns = df.columns

for i in columns :
    null_values_per_columns = null_values[i]
    percentage =(null_values_per_columns/ rows)*100
    print("null_values_per_columns", i, percentage,"%")

for i in columns:
    type = df[i].dtype
    print("type of column", i, type)
    


#outlier detection using IQR method

# Loop through numeric columns
for col in df.select_dtypes(include=['float64','int64']).columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]

    print(f"Column: {col}")
    print(f"Outlier count: {outliers.shape[0]}")
    if not outliers.empty:
        print("Outlier values:", outliers.values[:10])  # show 
        
    print("-"*40)
    
#imputing_null_values
    columns = df.columns
    if "ssc_percentage" in df.columns:
       df["ssc_percentage"] = df["ssc_percentage"].fillna(df["ssc_percentage"].mean(), inplace = True)
    if "hsc_percentage" in df.columns:
        df["hsc_percentage"] = df["hsc_percentage"].fillna(df["hsc_percentage"].mean(), inplace = True)
    if "employment_gap_months" in df.columns:
        df["employment_gap_months"] = df["employment_gap_months"].fillna(df["employment_gap_months"].median(), inplace = True)
    if "notice_period_days" in df.columns:
        df["notice_period_days"]  = df["notice_period_days"].fillna(df["notice_period_days"].median(), inplace = True)

        cat_columns = [
    "career_switch_willingness",  
    "layoff_history",
    "relocation_willingness",
    "job_role_match",
    "relevant_experience"
]
for col in cat_columns:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])
print("Remaining null values in categorical columns:")
print(df[cat_columns].isnull().sum())
df.to_csv("C:/Users/manoj/Downloads/job_prediction_dataset_cleaned.csv", index=False)
print("cleaned_data_saved")

