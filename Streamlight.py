import streamlit as st
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score

# -------------------------------
# Load and train model
# -------------------------------
df = pd.read_csv("C:/Users/manoj/Downloads/job_prediction_dataset_final__with_features_encoded.numeric.csv")
X = df.drop("status", axis=1)
y = df["status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

model = xgb.XGBClassifier(
    n_estimators=200, learning_rate=0.1, max_depth=6,
    scale_pos_weight=(len(y_train[y_train==0]) / len(y_train[y_train==1])),
    random_state=42, eval_metric="logloss"
)
model.fit(X_train, y_train)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🎓 Job Placement Prediction App")

st.write("Enter candidate details below to predict whether they will be **PLACED** or **NOT PLACED**.")

# Input fields
age_years = st.number_input("Age (years)", 18, 40, 25)
gender = st.selectbox("Gender", [0, 1])  # 0=Female, 1=Male
ssc_percentage = st.number_input("SSC Percentage", 0, 100, 75)
hsc_percentage = st.number_input("HSC Percentage", 0, 100, 70)
degree_percentage = st.number_input("Degree Percentage", 0, 100, 72)
technical_score = st.number_input("Technical Score", 0, 100, 80)
aptitude_score = st.number_input("Aptitude Score", 0, 100, 78)
communication_score = st.number_input("Communication Score", 0, 100, 76)
skills_match_percentage = st.number_input("Skills Match %", 0, 100, 85)
certifications_count = st.number_input("Certifications Count", 0, 10, 2)
internship_experience = st.number_input("Internship Experience (count)", 0, 10, 1)
years_of_experience = st.number_input("Years of Experience", 0, 20, 2)
job_role_match = st.selectbox("Job Role Match", [0, 1])
layoff_history = st.selectbox("Layoff History", [0, 1])
consistency_ctc = st.selectbox("Consistency CTC", [0, 1])
interview_avg = st.number_input("Interview Average", 0, 100, 80)
experience_category_Junior = st.selectbox("Experience Category Junior", [0, 1])
interview_performance_category_Good = st.selectbox("Interview Performance Good", [0, 1])
interview_performance_category_NeedsImprovement = st.selectbox("Interview Performance Needs Improvement", [0, 1])

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Placement"):
    candidate = pd.DataFrame([{
        "age_years": age_years,
        "gender": gender,
        "ssc_percentage": ssc_percentage,
        "hsc_percentage": hsc_percentage,
        "degree_percentage": degree_percentage,
        "technical_score": technical_score,
        "aptitude_score": aptitude_score,
        "communication_score": communication_score,
        "skills_match_percentage": skills_match_percentage,
        "certifications_count": certifications_count,
        "internship_experience": internship_experience,
        "years_of_experience": years_of_experience,
        "job_role_match": job_role_match,
        "layoff_history": layoff_history,
        "consistency_ctc": consistency_ctc,
        "interview_avg": interview_avg,
        "experience_category_Junior": experience_category_Junior,
        "interview_performance_category_Good": interview_performance_category_Good,
        "interview_performance_category_Needs Improvement": interview_performance_category_NeedsImprovement
    }])

    candidate = candidate.reindex(columns=X_train.columns, fill_value=0)
    prediction = model.predict(candidate)[0]
    probability = model.predict_proba(candidate)[0][1]

    st.subheader("📊 Prediction Result")
    st.write("Prediction:", "✅ PLACED" if prediction == 1 else "❌ NOT PLACED")
    st.write("Probability:", round(probability, 3))
