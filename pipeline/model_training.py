import logging
import joblib
import pandas as pd
from surprise import SVD, Reader, Dataset, accuracy
from surprise.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def train_model():
    log.info("Loading preprocessed data ...")
    df = pd.read_csv("/app/data/preprocessed_data.csv")
    log.info("Records: %d | customers: %d | products: %d",
             len(df), df["Customer ID"].nunique(), df["StockCode"].nunique())

    reader = Reader(rating_scale=(0, 5))
    data = Dataset.load_from_df(df[["Customer ID", "StockCode", "Normalized Price"]], reader)
    trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

    model = SVD(n_factors=100, n_epochs=20, lr_all=0.005, reg_all=0.02)
    log.info("Training SVD model  n_factors=100  n_epochs=20  lr=0.005  reg=0.02 ...")
    model.fit(trainset)

    predictions = model.test(testset)
    rmse = accuracy.rmse(predictions, verbose=False)
    mae  = accuracy.mae(predictions,  verbose=False)
    log.info("Validation — RMSE: %.4f | MAE: %.4f", rmse, mae)

    model_path = "/app/models/SVD_model.pkl"
    joblib.dump(model, model_path)
    log.info("Model saved to %s", model_path)
    return model
