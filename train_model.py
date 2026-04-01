"""
train_model.py — Build dataset from labelled playlists, then train XGBoost.
Run once: python train_model.py
"""

from __future__ import annotations
import os, pickle, logging
import numpy  as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing   import LabelEncoder, StandardScaler
from sklearn.metrics         import classification_report
from xgboost                 import XGBClassifier
from tqdm                    import tqdm

import ytmusic_pipeline as ytpipe
import audio_pipeline   as apipe
import lyrics_pipeline  as lpipe

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─── Labelled playlists ───────────────────────────────────────────────────────
PLAYLISTS = [
    ("https://music.youtube.com/playlist?list=PLOsbaAkxFQUvg82s4bEAtr_n21OREu3lK", "happy"),
    ("https://music.youtube.com/playlist?list=PLOsbaAkxFQUtsUgZ24KVjjs8oQhdpuwP",  "energetic"),
    ("https://music.youtube.com/playlist?list=PLOsbaAkxFQUtxMJ9LaaYzl5vOUtT2ZyCt", "sad"),
    ("https://music.youtube.com/playlist?list=PLOsbaAkxFQUs0LyO64oT0rHCFRCJ1D7gi", "chill"),
]

MAX_TRACKS   = 60    # per playlist — more = better model
RANDOM_STATE = 42
TEST_SIZE    = 0.20

FEATURE_COLS = [
    "tempo","energy","valence","danceability","loudness",
    "acousticness","speechiness","instrumentalness","liveness",
    "vader_compound","vader_pos","vader_neg","vader_neu",
    "transformer_label","transformer_score",
]
TARGET_COL   = "mood"
MODEL_DIR    = "models"
MODEL_PATH   = os.path.join(MODEL_DIR, "xgboost_mood.json")
LE_PATH      = os.path.join(MODEL_DIR, "label_encoder.pkl")
SCALER_PATH  = os.path.join(MODEL_DIR, "scaler.pkl")
DATASET_CSV  = os.path.join("data",   "dataset.csv")


# ─── Step 1: Build dataset ───────────────────────────────────────────────────
def build_dataset() -> pd.DataFrame:
    os.makedirs("data",     exist_ok=True)
    os.makedirs(MODEL_DIR,  exist_ok=True)

    lpipe.prewarm()
    all_rows: list[dict] = []

    for url, mood in PLAYLISTS:
        logger.info("Loading playlist [%s]: %s", mood, url)
        try:
            tracks = ytpipe.load_playlist(url, max_tracks=MAX_TRACKS)
        except Exception as exc:
            logger.error("Failed to load playlist %s: %s", url, exc)
            continue

        logger.info("  → %d tracks found", len(tracks))
        for track in tqdm(tracks, desc=f"  {mood}", unit="track"):
            vid    = track["video_id"]
            title  = track["title"]
            artist = track["artist"]
            dur    = track.get("duration_seconds", 210)

            audio = apipe.process_track(vid, duration_seconds=dur, title=title)
            sent  = lpipe.analyze_track_lyrics(vid, title=title)

            all_rows.append({
                "video_id":  vid,
                "title":     title,
                "artist":    artist,
                TARGET_COL:  mood,
                "has_lyrics":sent.get("has_lyrics", False),
                "lyrics_raw":sent.get("lyrics_raw", ""),
                # Audio features
                "tempo":            audio.get("tempo",            120.0),
                "energy":           audio.get("energy",           0.5),
                "valence":          audio.get("valence",          0.5),
                "danceability":     audio.get("danceability",     0.5),
                "loudness":         audio.get("loudness",        -10.0),
                "acousticness":     audio.get("acousticness",     0.3),
                "speechiness":      audio.get("speechiness",      0.1),
                "instrumentalness": audio.get("instrumentalness", 0.1),
                "liveness":         audio.get("liveness",         0.1),
                # Sentiment (VADER — transformer filled in below)
                "vader_compound":   sent.get("vader_compound",   0.0),
                "vader_pos":        sent.get("vader_pos",         0.0),
                "vader_neg":        sent.get("vader_neg",         0.0),
                "vader_neu":        sent.get("vader_neu",         1.0),
                "transformer_label":0,
                "transformer_score":0.5,
            })

    df = pd.DataFrame(all_rows)

    # Enrich with transformer in one CPU batch
    logger.info("Running transformer batch on %d tracks…", len(df))
    rows = df.to_dict("records")
    rows = lpipe.enrich_with_transformer(rows)
    df   = pd.DataFrame(rows)

    df.to_csv(DATASET_CSV, index=False)
    logger.info("Dataset saved → %s  (%d rows, %d per class avg)",
                DATASET_CSV, len(df),
                len(df) // max(df[TARGET_COL].nunique(), 1))
    return df


# ─── Step 2: Train XGBoost ───────────────────────────────────────────────────
def train(df: pd.DataFrame) -> XGBClassifier:
    df_clean = df[FEATURE_COLS + [TARGET_COL]].dropna()
    logger.info("Training on %d samples, %d features", len(df_clean), len(FEATURE_COLS))

    X     = df_clean[FEATURE_COLS].values.astype(float)
    y_raw = df_clean[TARGET_COL].values

    le     = LabelEncoder()
    y      = le.fit_transform(y_raw)
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sc, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    model = XGBClassifier(
        n_estimators      = 500,
        max_depth         = 5,
        learning_rate     = 0.04,
        subsample         = 0.80,
        colsample_bytree  = 0.80,
        min_child_weight  = 3,
        gamma             = 0.1,
        objective         = "multi:softprob",
        num_class         = len(le.classes_),
        eval_metric       = "mlogloss",
        random_state      = RANDOM_STATE,
        n_jobs            = -1,
    )

    # 5-fold CV
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_acc  = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy")
    logger.info("5-fold CV accuracy: %.4f ± %.4f", cv_acc.mean(), cv_acc.std())

    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=50)

    y_pred = model.predict(X_te)
    logger.info("Test report:\n%s",
                classification_report(y_te, y_pred, target_names=le.classes_))

    # Save artefacts
    model.save_model(MODEL_PATH)
    with open(LE_PATH,     "wb") as f: pickle.dump(le,     f)
    with open(SCALER_PATH, "wb") as f: pickle.dump(scaler, f)

    logger.info("Model   → %s", MODEL_PATH)
    logger.info("Encoder → %s", LE_PATH)
    logger.info("Scaler  → %s", SCALER_PATH)
    return model


# ─── Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("=== Step 1: Building dataset from playlists ===")
    df = build_dataset()

    if len(df) < 20:
        logger.error("Too few samples (%d). Check playlist URLs and retry.", len(df))
        raise SystemExit(1)

    logger.info("=== Step 2: Training XGBoost ===")
    train(df)
    logger.info("=== Done! Run: streamlit run app.py ===")