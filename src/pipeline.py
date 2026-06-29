import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ======================================
# LOAD DATASET
# ======================================

df = pd.read_csv("data/heart.csv",sep='\t')

# Remove duplicate rows
df = df.drop_duplicates()

print("=" * 60)
print("HEART DISEASE PREDICTION USING PIPELINE")
print("=" * 60)

# ======================================
# FEATURES AND TARGET
# ======================================

X = df.drop("target", axis=1)

y = df["target"]

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42

)

print("\nTraining Samples :", X_train.shape)

print("Testing Samples :", X_test.shape)

# ======================================
# CREATE PIPELINE
# ======================================

pipe = Pipeline([

    ("scaler", StandardScaler()),

    ("classifier", RandomForestClassifier(
        random_state=42,
        n_estimators=100
    ))

])

print("\nPipeline Created Successfully!")

# ======================================
# TRAIN MODEL
# ======================================

pipe.fit(X_train, y_train)

print("Model Trained Successfully!")

# ======================================
# PREDICTION
# ======================================

predictions = pipe.predict(X_test)

# ======================================
# EVALUATION
# ======================================

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy :", round(accuracy * 100,2), "%")

print("\nClassification Report")

print(classification_report(y_test, predictions))

print("\nConfusion Matrix")

print(confusion_matrix(y_test, predictions))

# ======================================
# SAVE PIPELINE
# ======================================

joblib.dump(

    pipe,

    "models/heart_pipeline.pkl"

)

print("\nPipeline Saved Successfully!")