from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
print("Flask model features:", model.n_features_in_)

@app.route("/")
def home():
    return render_template("index.html")
@app.route("/predict", methods=["POST"])
def predict():
    life_expectancy = float(request.form["life_expectancy"])
    mean_years_school = float(request.form["mean_years_school"])
    gross_income = float(request.form["gross_income"])

    features = np.array([[life_expectancy,
                          mean_years_school,
                          gross_income]])

    print("Features:", features)
    print("Shape:", features.shape)
    print("Model expects:", model.n_features_in_)

    prediction = model.predict(features)

    return render_template(
        "index.html",
        prediction_text=f"Predicted HDI Score : {prediction[0]:.3f}"
    )


if __name__ == "__main__":
    app.run(debug=True)