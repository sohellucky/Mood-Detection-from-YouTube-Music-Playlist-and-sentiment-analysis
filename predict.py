"""
predict.py — Single-track inference CLI + reusable predict() function.

Usage:
    python predict.py --video_id <YT_VIDEO_ID>
    python predict.py --url "https://music.youtube.com/watch?v=<ID>"
"""

from __future__ import annotations
import argparse
import json
import os
import pickle
import logging
import numpy as np
from xgboost import XGBClassifier

from constants      import (FEATURE_COLS, MODEL_PATH, LABEL_ENC_PATH,
                             SCALER_PATH)
import audio_pipeline   as apipe
import lyrics_pipeline  as lpipe

logger = logging.getLogger(__name__)

# ─── Model loading (cached) ───────────────────────────────────────────────────
_model   = None
_le      = None
_scaler  = None


def _load_artifacts():
    global _model, _le, _scaler
    if _model is not None:
        return
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No model found at {MODEL_PATH}. Run train_model.py first."
        )
    _model = XGBClassifier()
    _model.load_model(MODEL_PATH)

    with open(LABEL_ENC_PATH, "rb") as f:
        _le = pickle.load(f)

    with open(SCALER_PATH, "rb") as f:
        _scaler = pickle.load(f)


# ─── Inference ────────────────────────────────────────────────────────────────

def predict_track(video_id: str) -> dict:
    """
    Full inference pipeline for one track.

    Returns:
        {
          "video_id": ...,
          "mood": "energetic",            # predicted label
          "probabilities": {              # per-class confidence
              "energetic": 0.72, ...
          },
          "audio_features": {...},
          "sentiment_features": {...},
        }
    """
    _load_artifacts()

    # 1. Extract features
    audio = apipe.process_track(video_id)
    sent  = lpipe.analyze_track_lyrics(video_id)

    feature_row = {
        **{k: audio.get(k, 0) for k in [
            "tempo","energy","valence","danceability",
            "loudness","acousticness","speechiness",
            "instrumentalness","liveness",
        ]},
        "vader_compound":    sent.get("vader_compound",    0.0),
        "vader_pos":         sent.get("vader_pos",         0.0),
        "vader_neg":         sent.get("vader_neg",         0.0),
        "vader_neu":         sent.get("vader_neu",         1.0),
        "transformer_label": sent.get("transformer_label", 0),
        "transformer_score": sent.get("transformer_score", 0.5),
    }

    X = np.array([[feature_row[f] for f in FEATURE_COLS]])
    X_scaled = _scaler.transform(X)

    # 2. Predict
    proba  = _model.predict_proba(X_scaled)[0]
    idx    = int(np.argmax(proba))
    mood   = _le.inverse_transform([idx])[0]
    probs  = {label: float(p) for label, p in zip(_le.classes_, proba)}

    return {
        "video_id":          video_id,
        "mood":              mood,
        "probabilities":     probs,
        "audio_features":    {k: audio.get(k) for k in [
            "tempo","energy","valence","danceability",
            "loudness","acousticness","speechiness",
            "instrumentalness","liveness",
        ]},
        "sentiment_features": {
            "vader_compound":    sent.get("vader_compound"),
            "vader_pos":         sent.get("vader_pos"),
            "vader_neg":         sent.get("vader_neg"),
            "vader_neu":         sent.get("vader_neu"),
            "transformer_label": sent.get("transformer_label"),
            "transformer_score": sent.get("transformer_score"),
        },
    }


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Predict mood for a single track.")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video_id", help="YouTube video ID")
    group.add_argument("--url",      help="YouTube Music URL (watch?v=...)")
    args = parser.parse_args()

    if args.url:
        import re
        m = re.search(r"[?&]v=([A-Za-z0-9_-]+)", args.url)
        if not m:
            raise ValueError("Cannot parse video ID from URL")
        vid = m.group(1)
    else:
        vid = args.video_id

    result = predict_track(vid)
    print(json.dumps(result, indent=2))