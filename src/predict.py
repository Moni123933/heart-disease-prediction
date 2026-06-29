import pandas as pd
import joblib

print("=" * 60)
print("HEART DISEASE PREDICTION SYSTEM")
print("=" * 60)

# ==========================================
# LOAD SAVED PIPELINE
# ==========================================

pipe = joblib.load("models/heart_pipeline.pkl")

# ==========================================
# GET USER INPUT
# ==========================================

age = int(input("Enter Age: "))
sex = int(input("Enter Sex (1=Male, 0=Female): "))
cp = int(input("Enter Chest Pain Type (0-3): "))
trestbps = int(input("Enter Resting Blood Pressure: "))
chol = int(input("Enter Cholesterol: "))
fbs = int(input("Fasting Blood Sugar >120? (1=Yes, 0=No): "))
restecg = int(input("Rest ECG Result (0-2): "))
thalach = int(input("Maximum Heart Rate: "))
exang = int(input("Exercise Induced Angina (1=Yes, 0=No): "))
oldpeak = float(input("Oldpeak: "))
slope = int(input("Slope (0-2): "))
ca = int(input("Number of Major Vessels (0-4): "))
thal = int(input("Thal (0-3): "))

# ==========================================
# CREATE DATAFRAME
# ==========================================

new_patient = pd.DataFrame([[
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal
]], columns=[
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal"
])

# ==========================================
# PREDICT
# ==========================================

prediction = pipe.predict(new_patient)

probability = pipe.predict_proba(new_patient)

# ==========================================
# DISPLAY RESULT
# ==========================================

print("\n" + "=" * 60)

if prediction[0] == 1:
    print("Prediction: ❤️ HEART DISEASE DETECTED")
else:
    print("Prediction: ✅ NO HEART DISEASE")

print("\nConfidence:")

print(f"No Disease : {probability[0][0]*100:.2f}%")
print(f"Disease    : {probability[0][1]*100:.2f}%")

print("=" * 60)