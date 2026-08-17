from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained pipeline
with open("equipment.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    equipment_type = request.form["type"]
    age = float(request.form["age"])
    rpm = float(request.form["rpm"])
    vibration = float(request.form["vibration"])
    temp = float(request.form["temp"])
    pressure = float(request.form["pressure"])
    oil_temp = float(request.form["oil_temp"])

    input_data = pd.DataFrame([{
        "type": equipment_type,
        "age": age,
        "rpm": rpm,
        "vibration": vibration,
        "temp": temp,
        "pressure": pressure,
        "oil_temp": oil_temp
    }])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        result = "Equipment Failure Predicted"
        status = "danger"
    else:
        result = "Equipment Operating Normally"
        status = "success"

    return render_template(
        "index.html",
        prediction=result,
        status=status
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)