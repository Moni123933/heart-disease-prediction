import pandas as pd

from sklearn.model_selection import cross_val_score

from sklearn.ensemble import RandomForestClassifier

# Load Dataset

df = pd.read_csv("data/heart.csv",sep='\t')

df = df.drop_duplicates()

X = df.drop("target", axis=1)

y = df["target"]

model = RandomForestClassifier(random_state=42)

scores = cross_val_score(

    model,

    X,

    y,

    cv=5,

    scoring="accuracy"

)

print("Fold Accuracies")

print(scores)

print("\nAverage Accuracy")

print(scores.mean())