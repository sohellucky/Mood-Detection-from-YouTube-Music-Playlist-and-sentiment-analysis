"""
constants.py — All constants: feature names, paths, hyperparams, mood labels
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR        = "data"
MODEL_DIR       = "models"
DATASET_CSV     = os.path.join(DATA_DIR, "dataset.csv")
MODEL_PATH      = os.path.join(MODEL_DIR, "xgboost_mood.json")
LABEL_ENC_PATH  = os.path.join(MODEL_DIR, "label_encoder.pkl")
SCALER_PATH     = os.path.join(MODEL_DIR, "scaler.pkl")

# ─── Mood Labels ──────────────────────────────────────────────────────────────
MOOD_LABELS = ["energetic", "happy", "sad", "chill"]

MOOD_COLOURS = {
    "energetic": "#E05252",
    "happy":     "#E8C547",
    "sad":       "#5B7BE8",
    "chill":     "#4ECDC4",
}

# ─── Audio Features (Spotify / librosa-derived) ───────────────────────────────
AUDIO_FEATURES = [
    "tempo",
    "energy",
    "valence",
    "danceability",
    "loudness",
    "acousticness",
    "speechiness",
    "instrumentalness",
    "liveness",
]

# ─── Sentiment Features (VADER compound scores per mood bucket) ───────────────
SENTIMENT_FEATURES = [
    "vader_compound",
    "vader_pos",
    "vader_neg",
    "vader_neu",
    "transformer_label",   # mapped: POSITIVE → 1, NEGATIVE → 0
    "transformer_score",   # confidence 0–1
]

# ─── Full feature set used for training ───────────────────────────────────────
FEATURE_COLS = AUDIO_FEATURES + SENTIMENT_FEATURES

TARGET_COL = "mood"

# ─── XGBoost Hyperparameters ─────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     400,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder": False,
    "eval_metric":      "mlogloss",
    "random_state":     42,
    "n_jobs":           -1,
}

# ─── Transformer model for lyrics sentiment ───────────────────────────────────
TRANSFORMER_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"

# ─── Misc ─────────────────────────────────────────────────────────────────────
LYRICS_MAX_TOKENS  = 512   # transformer truncation
RANDOM_STATE       = 42
TEST_SIZE          = 0.2