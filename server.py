import os
import time
import logging
import joblib
import pandas as pd
from flask import Flask, request, jsonify

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("recommender")

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "/app/models/final_recommendation_model.pkl")
DATA_PATH  = os.environ.get("DATA_PATH",  "/app/data/preprocessed_data.csv")
MAX_TOP_N  = int(os.environ.get("MAX_RECOMMENDATIONS", 50))
MAX_BATCH  = int(os.environ.get("MAX_BATCH_SIZE", 20))

model            = None
stock_codes      = []
model_loaded_at  = None
data_row_count   = 0


def load_artifacts():
    global model, stock_codes, model_loaded_at, data_row_count

    if os.path.exists(MODEL_PATH):
        t0 = time.time()
        model = joblib.load(MODEL_PATH)
        model_loaded_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        log.info("Model loaded in %.2fs  path=%s  type=%s",
                 time.time() - t0, MODEL_PATH, type(model).__name__)
    else:
        log.warning("Model file not found at %s — /recommend will return 503", MODEL_PATH)

    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        stock_codes    = df["StockCode"].astype(str).unique().tolist()
        data_row_count = len(df)
        log.info("Catalog loaded: %d unique products from %d rows", len(stock_codes), data_row_count)
    else:
        log.warning("Data file not found at %s — catalog will be empty", DATA_PATH)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _top_n_for(customer_id, top_n):
    predictions = sorted(
        ((code, model.predict(str(customer_id), code).est) for code in stock_codes),
        key=lambda x: x[1],
        reverse=True,
    )
    return [
        {"rank": i + 1, "stock_code": code, "predicted_rating": round(score, 4)}
        for i, (code, score) in enumerate(predictions[:top_n])
    ]


def _model_required(fn):
    from functools import wraps
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if model is None:
            return jsonify({"error": "Model not loaded — check server logs"}), 503
        return fn(*args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/healthz", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "catalog_size": len(stock_codes),
    }), 200


@app.route("/model/info", methods=["GET"])
@_model_required
def model_info():
    return jsonify({
        "model_type":      type(model).__name__,
        "loaded_at":       model_loaded_at,
        "n_factors":       getattr(model, "n_factors", None),
        "n_epochs":        getattr(model, "n_epochs", None),
        "lr_all":          getattr(model, "lr_all", None),
        "reg_all":         getattr(model, "reg_all", None),
        "catalog_size":    len(stock_codes),
        "data_rows":       data_row_count,
        "max_top_n":       MAX_TOP_N,
        "max_batch_size":  MAX_BATCH,
    })


@app.route("/recommend", methods=["POST"])
@_model_required
def recommend():
    body = request.get_json(force=True, silent=True)
    if not body:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    customer_id = body.get("customer_id")
    if customer_id is None:
        return jsonify({"error": "'customer_id' is required"}), 400

    top_n = body.get("top_n", 10)
    if not isinstance(top_n, int) or top_n < 1:
        return jsonify({"error": "'top_n' must be a positive integer"}), 400
    top_n = min(top_n, MAX_TOP_N)

    t0 = time.time()
    recs = _top_n_for(customer_id, top_n)
    elapsed = round(time.time() - t0, 3)

    log.info("recommend  customer=%s  top_n=%d  time=%.3fs", customer_id, top_n, elapsed)
    return jsonify({
        "customer_id":     customer_id,
        "top_n":           top_n,
        "inference_time_s": elapsed,
        "recommendations": recs,
    })


@app.route("/recommend/batch", methods=["POST"])
@_model_required
def recommend_batch():
    """Recommendations for up to MAX_BATCH customers in a single request."""
    body = request.get_json(force=True, silent=True)
    if not body:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    customer_ids = body.get("customer_ids")
    if not customer_ids or not isinstance(customer_ids, list):
        return jsonify({"error": "'customer_ids' must be a non-empty list"}), 400
    if len(customer_ids) > MAX_BATCH:
        return jsonify({"error": f"'customer_ids' may contain at most {MAX_BATCH} entries"}), 400

    top_n = min(int(body.get("top_n", 10)), MAX_TOP_N)

    t0 = time.time()
    results = {str(cid): _top_n_for(cid, top_n) for cid in customer_ids}
    elapsed = round(time.time() - t0, 3)

    log.info("batch recommend  customers=%d  top_n=%d  time=%.3fs",
             len(customer_ids), top_n, elapsed)
    return jsonify({"top_n": top_n, "inference_time_s": elapsed, "results": results})


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    load_artifacts()
    port = int(os.environ.get("PORT", 8080))
    log.info("Starting Retail Recommender API on port %d", port)
    app.run(host="0.0.0.0", port=port)
