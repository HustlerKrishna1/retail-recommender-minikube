import logging
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def preprocess_data():
    log.info("Loading raw data from /app/data/online_retail_II.xlsx ...")
    df = pd.read_excel("/app/data/online_retail_II.xlsx")
    log.info("Raw records loaded: %d", len(df))

    df["Total Price"] = df["Quantity"] * df["Price"]

    # Keep only positive-value transactions
    df = df[df["Total Price"] > 0].copy()

    # Drop rows missing key fields
    before = len(df)
    df = df.dropna(subset=["Customer ID", "StockCode", "Total Price"])
    log.info("Dropped %d rows with null Customer ID / StockCode / Total Price", before - len(df))

    # Normalise Total Price to 0-5 rating scale
    min_p = df["Total Price"].min()
    max_p = df["Total Price"].max()
    df["Normalized Price"] = 5 * (df["Total Price"] - min_p) / (max_p - min_p)

    out_path = "/app/data/preprocessed_data.csv"
    df.to_csv(out_path, index=False)

    log.info(
        "Preprocessing complete → %s | records: %d | customers: %d | products: %d",
        out_path, len(df),
        df["Customer ID"].nunique(),
        df["StockCode"].nunique(),
    )
    return df
