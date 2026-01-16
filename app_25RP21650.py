from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# ===============================
# Load saved artifacts
# ===============================
MODEL_PATH = "deployment/best_heart_disease_model.pkl"
CLASSES_PATH = "deployment/class_names.txt"

model = joblib.load(MODEL_PATH)

# Load class names (order matters!)
with open(CLASSES_PATH, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

# ===============================
# Routes
# ===============================
@app.route("/")
def home():
    return render_template("index_25RP21650.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # Convert JSON → DataFrame (single row)
        input_df = pd.DataFrame([data])

        # Predict class
        prediction = model.predict(input_df)[0]

        # Predict probabilities
        probabilities = model.predict_proba(input_df)[0]

        # Map class → probability
        class_probabilities = {
            class_names[i]: float(probabilities[i])
            for i in range(len(class_names))
        }

        # Confidence = probability of predicted class
        predicted_index = class_names.index(prediction)
        confidence = float(probabilities[predicted_index])

        return jsonify({
            "predicted_class": prediction,
            "confidence": confidence,
            "class_probabilities": class_probabilities
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Heart Disease Risk Prediction API is running!")
    app.run(debug=True)