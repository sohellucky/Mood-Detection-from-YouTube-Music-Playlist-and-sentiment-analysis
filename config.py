"""
config.py — Runtime config with optional environment-variable overrides.
"""

import os
from constants import (
    DATA_DIR, MODEL_DIR, DATASET_CSV,
    MODEL_PATH, LABEL_ENC_PATH, SCALER_PATH,
    XGB_PARAMS, TRANSFORMER_MODEL,
)

class Config:
    # Paths — override via env vars
    data_dir        = os.getenv("DATA_DIR",        DATA_DIR)
    model_dir       = os.getenv("MODEL_DIR",       MODEL_DIR)
    dataset_csv     = os.getenv("DATASET_CSV",     DATASET_CSV)
    model_path      = os.getenv("MODEL_PATH",      MODEL_PATH)
    label_enc_path  = os.getenv("LABEL_ENC_PATH",  LABEL_ENC_PATH)
    scaler_path     = os.getenv("SCALER_PATH",     SCALER_PATH)

    # API keys
    spotify_client_id     = os.getenv("SPOTIFY_CLIENT_ID",     "")
    spotify_client_secret = os.getenv("SPOTIFY_CLIENT_SECRET", "")

    # Model
    transformer_model = os.getenv("TRANSFORMER_MODEL", TRANSFORMER_MODEL)

    # Flask / Streamlit
    debug  = os.getenv("DEBUG",  "false").lower() == "true"
    port   = int(os.getenv("PORT", "8501"))

    # XGBoost — allow overriding n_estimators and learning_rate
    xgb_params = {
        **XGB_PARAMS,
        "n_estimators":  int(os.getenv("XGB_N_ESTIMATORS",  XGB_PARAMS["n_estimators"])),
        "learning_rate": float(os.getenv("XGB_LR",          XGB_PARAMS["learning_rate"])),
    }


cfg = Config()