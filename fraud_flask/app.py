from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import os

app = Flask(__name__)

# ── Global model state ──────────────────────
model = None
train_acc = None
test_acc = None
dataset_stats = {}


def train_model(filepath):
    global model, train_acc, test_acc, dataset_stats

    df = pd.read_csv(filepath)

    legit = df[df["Class"] == 0]
    fraud = df[df["Class"] == 1]
    legit_sample = legit.sample(n=len(fraud), random_state=42)
    balanced_df = pd.concat([legit_sample, fraud], axis=0)

    X = balanced_df.drop(columns="Class", axis=1)
    y = balanced_df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    train_acc = round(model.score(X_train, y_train) * 100, 2)
    test_acc = round(model.score(X_test,  y_test) * 100, 2)

    dataset_stats = {
        "total":  int(len(df)),
        "fraud":  int(df["Class"].sum()),
        "legit":  int((df["Class"] == 0).sum()),
        "features": int(X.shape[1]),
    }


# Auto-train if dataset exists next to app.py
_default_csv = os.path.join(os.path.dirname(__file__), "creditcard.csv")
if os.path.exists(_default_csv):
    train_model(_default_csv)


# ── Routes ──────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "Please upload a CSV file"}), 400
    save_path = os.path.join(os.path.dirname(__file__), "creditcard.csv")
    f.save(save_path)
    try:
        train_model(save_path)
        return jsonify({
            "success": True,
            "train_acc": train_acc,
            "test_acc":  test_acc,
            "stats":     dataset_stats,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not trained. Upload creditcard.csv first."}), 400
    data = request.get_json()
    try:
        features = np.array(data["features"], dtype=float).reshape(1, -1)
        pred = int(model.predict(features)[0])
        proba = model.predict_proba(features)[0].tolist()
        return jsonify({
            "prediction":  pred,
            "label":       "FRAUDULENT" if pred == 1 else "LEGITIMATE",
            "confidence":  round(max(proba) * 100, 2),
            "prob_legit":  round(proba[0] * 100, 2),
            "prob_fraud":  round(proba[1] * 100, 2),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/status")
def status():
    if model is None:
        return jsonify({"trained": False})
    return jsonify({
        "trained":    True,
        "train_acc":  train_acc,
        "test_acc":   test_acc,
        "stats":      dataset_stats,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
