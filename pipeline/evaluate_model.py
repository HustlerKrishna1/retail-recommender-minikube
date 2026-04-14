import logging
import joblib
import pandas as pd
from surprise import Reader, Dataset, accuracy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def evaluate_model():
    log.info("Loading data and model for evaluation ...")
    df    = pd.read_csv("/app/data/preprocessed_data.csv")
    model = joblib.load("/app/models/SVD_model.pkl")

    reader   = Reader(rating_scale=(0, 5))
    data     = Dataset.load_from_df(df[["Customer ID", "StockCode", "Normalized Price"]], reader)
    trainset = data.build_full_trainset()
    testset  = trainset.build_testset()

    predictions = model.test(testset)

    rmse = accuracy.rmse(predictions, verbose=False)
    mae  = accuracy.mae(predictions,  verbose=False)

    # Coverage: fraction of catalog items the model can predict on
    predicted_items = {pred.iid for pred in predictions}
    all_items       = {str(code) for code in df["StockCode"].unique()}
    coverage        = len(predicted_items) / len(all_items) if all_items else 0.0

    # Bias: mean signed error (positive = over-predicting)
    mean_error = sum(p.r_ui - p.est for p in predictions) / len(predictions)

    metrics = {
        "rmse":     round(rmse, 6),
        "mae":      round(mae,  6),
        "coverage": round(coverage, 4),
        "mean_error": round(mean_error, 6),
        "n_predictions": len(predictions),
    }

    metrics_path = "/app/data/metrics.txt"
    with open(metrics_path, "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

    log.info(
        "Evaluation complete — RMSE: %.4f | MAE: %.4f | Coverage: %.1f%% | Bias: %.4f",
        rmse, mae, coverage * 100, mean_error,
    )
    return metrics
