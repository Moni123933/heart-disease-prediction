import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
# Load Dataset

df = pd.read_csv("data/heart.csv",sep='\t')

df = df.drop_duplicates()

X = df.drop("target", axis=1)

y = df["target"]

parameters = {

    "n_estimators":[50,100,200],

    "max_depth":[3,5,10,None],

    "min_samples_split":[2,5,10]

}

rf = RandomForestClassifier(random_state=42)

grid = GridSearchCV(

    estimator=rf,

    param_grid=parameters,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

grid.fit(X,y)

print("Best Parameters")

print(grid.best_params_)

print("\nBest Accuracy")

print(grid.best_score_)