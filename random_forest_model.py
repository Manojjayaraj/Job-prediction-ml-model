import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("C:/Users/manoj/Downloads/job_prediction_dataset_final__with_features_encoded.numeric.csv")
X = df.drop("status", axis=1)
y = df["status"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train Random Forest
model = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# Feature importance
importances = model.feature_importances_
print("\nTop Features:")
print(pd.Series(importances, index=X.columns).sort_values(ascending=False).head(10))

new_candidate = pd.DataFrame([{
    "age_years": 25,
    "gender": 1,
    "ssc_percentage": 50,
    "hsc_percentage": 55,
    "degree_percentage": 57,
    "technical_score": 58,
    "aptitude_score": 51,
    "communication_score": 52,
    "skills_match_percentage": 56,
    "certifications_count": 2,
    "internship_experience": 1,
    "years_of_experience": 1,
    "job_role_match": 1,
    "layoff_history": 0,
    "consistency_ctc": 1,
    "interview_avg": 82,
    "experience_category_Junior": 1,
    "interview_performance_category_Good": 1,
    "interview_performance_category_Needs Improvement": 0
}])
new_candidate = new_candidate.reindex(columns=X_train.columns, fill_value=0)

# Predict with trained model
prediction = model.predict(new_candidate)[0]
probability = model.predict_proba(new_candidate)[0][1]

# Print results
print("\nCandidate Prediction:")
print("Prediction:", "PLACED" if prediction == 1 else "NOT PLACED")
print("Probability:", probability)