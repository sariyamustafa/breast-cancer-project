from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    values = []

    for i in range(30):
        values.append(float(request.form[f"feature{i}"]))

    prediction = model.predict([values])[0]

    if prediction == 1:
        result = "Malignant"
    else:
        result = "Benign"

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)