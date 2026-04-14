import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "/app/models/final_recommendation_model.pkl")
DATA_PATH = os.environ.get("DATA_PATH", "/app/data/preprocessed_data.csv")

model = None
stock_codes = []


def load_model():
    global model, stock_codes
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print(f"WARNING: model not found at {MODEL_PATH}")

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        stock_codes = df["StockCode"].unique().tolist()
        print(f"Loaded {len(stock_codes)} unique stock codes")
    else:
        print(f"WARNING: data not found at {DATA_PATH}")


@app.route("/healthz", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/recommend", methods=["POST"])
def recommend():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503

    body = request.get_json(force=True)
    customer_id = body.get("customer_id")
    top_n = int(body.get("top_n", 10))

    if customer_id is None:
        return jsonify({"error": "customer_id is required"}), 400

    predictions = [
        (code, model.predict(customer_id, code).est)
        for code in stock_codes
    ]
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_items = [
        {"stock_code": code, "predicted_rating": round(score, 4)}
        for code, score in predictions[:top_n]
    ]

    return jsonify({"customer_id": customer_id, "recommendations": top_items})


if __name__ == "__main__":
    load_model()
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
