import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv("data/heart.csv",sep='\t')

# Remove duplicates

df = df.drop_duplicates()

# Features

X = df.drop("target", axis=1)

# Target

y = df["target"]

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=100

)

# ==========================================
# FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# Save scaler

joblib.dump(scaler, "models/scaler.pkl")

# ==========================================
# MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(random_state=42),

    "XGBoost": XGBClassifier(eval_metric="logloss"),

    "LightGBM": LGBMClassifier(),

    "CatBoost": CatBoostClassifier(verbose=0)

}

# ==========================================
# TRAIN ALL MODELS
# ==========================================

results = []

best_accuracy = 0

best_model = None

best_name = ""

for name, model in models.items():

    print("\n" + "="*60)

    print(name)

    print("="*60)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions)

    recall = recall_score(y_test, predictions)

    f1 = f1_score(y_test, predictions)

    print("Accuracy :", round(accuracy*100,2),"%")

    print("Precision :", round(precision*100,2),"%")

    print("Recall :", round(recall*100,2),"%")

    print("F1 Score :", round(f1*100,2),"%")

    results.append([

        name,

        accuracy,

        precision,

        recall,

        f1

    ])

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

        best_name = name

# ==========================================
# SAVE BEST MODEL
# ==========================================

joblib.dump(

    best_model,

    "models/best_model.pkl"

)

print("\n")

print("="*60)

print("BEST MODEL")

print("="*60)

print(best_name)

print("Accuracy :", round(best_accuracy*100,2),"%")

print("\nModel Saved Successfully!")