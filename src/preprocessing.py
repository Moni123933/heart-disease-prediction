import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# ===========================
# Load Dataset
# ===========================

df = pd.read_csv("data/heart.csv",sep='\t')

print("="*60)
print("DATA PREPROCESSING")
print("="*60)

# ===========================
# Dataset Shape
# ===========================

print("\nDataset Shape:")
print(df.shape)

# ===========================
# Missing Values
# ===========================

print("\nMissing Values:")
print(df.isnull().sum())

# ===========================
# Duplicate Values
# ===========================

duplicates = df.duplicated().sum()

print("\nDuplicate Rows:", duplicates)

if duplicates > 0:
    df = df.drop_duplicates()

print("\nDataset Shape After Removing Duplicates")
print(df.shape)

# ===========================
# Features and Target
# ===========================

X = df.drop("target", axis=1)

y = df["target"]

print("\nFeature Shape:", X.shape)

print("Target Shape:", y.shape)

# ===========================
# Train Test Split
# ===========================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42
)

print("\nTraining Features:", X_train.shape)

print("Testing Features:", X_test.shape)

# ===========================
# Feature Scaling
# ===========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# Save Scaler

joblib.dump(scaler, "models/scaler.pkl")

print("\nScaler Saved Successfully!")

print("\nPreprocessing Completed Successfully!")