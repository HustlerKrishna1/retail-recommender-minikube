import json
import logging
import time
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def save_model():
    src  = "/app/models/SVD_model.pkl"
    dest = "/app/models/final_recommendation_model.pkl"

    log.info("Loading model from %s ...", src)
    model = joblib.load(src)

    joblib.dump(model, dest)
    log.info("Final model saved to %s", dest)

    # Write a sidecar metadata file for traceability
    meta = {
        "saved_at":   time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_type": type(model).__name__,
        "n_factors":  getattr(model, "n_factors", None),
        "n_epochs":   getattr(model, "n_epochs",  None),
        "lr_all":     getattr(model, "lr_all",    None),
        "reg_all":    getattr(model, "reg_all",   None),
        "source":     src,
        "output":     dest,
    }
    meta_path = "/app/models/model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Metadata written to %s", meta_path)
    return model
