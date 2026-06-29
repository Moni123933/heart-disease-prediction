from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model only once when Flask starts
model = joblib.load("models/heart_pipeline.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict")
def predict():
    return render_template("predict.html")


@app.route("/result", methods=["POST"])
def result():

    # Read values from form
    age = int(request.form["age"])
    sex = int(request.form["sex"])
    cp = int(request.form["cp"])
    trestbps = int(request.form["trestbps"])
    chol = int(request.form["chol"])
    fbs = int(request.form["fbs"])
    restecg = int(request.form["restecg"])
    thalach = int(request.form["thalach"])
    exang = int(request.form["exang"])
    oldpeak = float(request.form["oldpeak"])
    slope = int(request.form["slope"])
    ca = int(request.form["ca"])
    thal = int(request.form["thal"])

    # Create DataFrame
    patient = pd.DataFrame([[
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

    # Predict
    prediction = model.predict(patient)[0]

    probability = model.predict_proba(patient)

    disease_probability = round(probability[0][1] * 100, 2)

    no_disease_probability = round(probability[0][0] * 100, 2)

    if prediction == 1:
        result = "Heart Disease Detected"
        color = "#ff4d6d"
    else:
        result = "No Heart Disease"
        color = "#22c55e"

    return render_template(
        "result.html",
        result=result,
        color=color,
        disease=disease_probability,
        no_disease=no_disease_probability,
        age=age,
        bp=trestbps,
        chol=chol,
        hr=thalach
    )


if __name__ == "__main__":
    app.run(debug=True)