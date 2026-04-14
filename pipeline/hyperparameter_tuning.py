import logging
import time
import joblib
import pandas as pd
from surprise import SVD, Reader, Dataset
from surprise.model_selection import GridSearchCV

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def tune_hyperparameters():
    log.info("Loading preprocessed data for hyperparameter tuning ...")
    df = pd.read_csv("/app/data/preprocessed_data.csv")

    reader = Reader(rating_scale=(0, 5))
    data = Dataset.load_from_df(df[["Customer ID", "StockCode", "Normalized Price"]], reader)

    param_grid = {
        "n_factors": [50, 100, 150],
        "n_epochs":  [20, 30],
        "lr_all":    [0.002, 0.005],
        "reg_all":   [0.02, 0.1],
    }

    total_combinations = (
        len(param_grid["n_factors"]) * len(param_grid["n_epochs"]) *
        len(param_grid["lr_all"])   * len(param_grid["reg_all"])
    )
    log.info("Grid search: %d combinations × 3-fold CV = %d fits",
             total_combinations, total_combinations * 3)

    t0 = time.time()
    gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=3, n_jobs=-1)
    gs.fit(data)
    elapsed = time.time() - t0

    best_params = gs.best_params["rmse"]
    best_rmse   = gs.best_score["rmse"]
    best_mae    = gs.best_score["mae"]
    log.info("Grid search complete in %.1fs — best RMSE: %.4f | MAE: %.4f", elapsed, best_rmse, best_mae)
    log.info("Best params: %s", best_params)

    with open("/app/data/best_params.txt", "w") as f:
        f.write(f"params={best_params}\nrmse={best_rmse}\nmae={best_mae}\n")

    # Retrain on full dataset with best params
    log.info("Retraining on full dataset with best hyperparameters ...")
    best_model = SVD(
        n_factors=best_params["n_factors"],
        n_epochs=best_params["n_epochs"],
        lr_all=best_params["lr_all"],
        reg_all=best_params["reg_all"],
    )
    trainset = data.build_full_trainset()
    best_model.fit(trainset)

    model_path = "/app/models/SVD_model.pkl"
    joblib.dump(best_model, model_path)
    log.info("Tuned model saved to %s", model_path)
    return best_model
