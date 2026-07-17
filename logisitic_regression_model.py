import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("C:/Users/manoj/Downloads/job_prediction_dataset_final__with_features_encoded.numeric.csv")
X = df.drop("status", axis=1)
y = df["status"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression
model = LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear")
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# --- Real-time candidate prediction ---
new_candidate = pd.DataFrame([{
    "age_years": 26,
    "gender": 1,  # Male
    "ssc_percentage": 84,
    "hsc_percentage": 82,
    "degree_percentage": 80,
    "technical_score": 87,       # Strong technical
    "aptitude_score": 83,        # Strong aptitude
    "communication_score": 88,   # Good communication
    "skills_match_percentage": 89,  # High skills match
    "certifications_count": 4,
    "internship_experience": 4,  # Multiple internships
    "years_of_experience": 2,    # Some real experience
    "job_role_match": 0,         # Role aligned
    "layoff_history": 0,         # No layoffs
    "consistency_ctc": 1,        # Salary expectations consistent
    "interview_avg": 85,         # Strong interview
    "experience_category_Junior": 1,
    "interview_performance_category_Good": 1,
    "interview_performance_category_Needs Improvement": 0
}])

# Align with training columns
new_candidate = new_candidate.reindex(columns=X_train.columns, fill_value=0)
new_candidate_scaled = scaler.transform(new_candidate)

# Predict with trained Logistic Regression model
prediction = model.predict(new_candidate_scaled)[0]
probability = model.predict_proba(new_candidate_scaled)[0][1]

print("\nReal-Time Candidate Prediction:")
print("Prediction:", "PLACED" if prediction == 1 else "NOT PLACED")
print("Probability:", probability)
