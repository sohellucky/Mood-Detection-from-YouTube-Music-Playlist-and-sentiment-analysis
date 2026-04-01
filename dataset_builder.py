"""
dataset_builder.py — End-to-end pipeline: playlist URL(s) → feature CSV.
Combines audio features (librosa) + sentiment features (VADER + Transformer).
"""

from __future__ import annotations
import os
import logging
import pandas as pd
from tqdm import tqdm

from constants   import DATASET_CSV, FEATURE_COLS, TARGET_COL
from config      import cfg
import ytmusic_pipeline as ytpipe
import audio_pipeline   as apipe
import lyrics_pipeline  as lpipe

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def build_dataset(
    playlist_urls: list[str],
    mood_labels:   list[str],
    max_tracks:    int = 50,
    out_csv:       str = DATASET_CSV,
) -> pd.DataFrame:
    """
    Build a labelled feature CSV from a list of playlist URLs.

    Args:
        playlist_urls:  One URL per mood class (order must match mood_labels).
        mood_labels:    Mood string per playlist, e.g. ["energetic", "happy", ...].
        max_tracks:     Max tracks to pull per playlist.
        out_csv:        Path to save the final CSV.

    Returns:
        Combined DataFrame saved to `out_csv`.
    """
    assert len(playlist_urls) == len(mood_labels), \
        "playlist_urls and mood_labels must have the same length"

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    all_rows: list[dict] = []

    for url, mood in zip(playlist_urls, mood_labels):
        logger.info("Processing playlist: %s  [%s]", url, mood)
        try:
            tracks = ytpipe.load_playlist(url, max_tracks=max_tracks)
        except Exception as exc:
            logger.error("Could not load playlist %s: %s", url, exc)
            continue

        for track in tqdm(tracks, desc=f"  {mood}", unit="track"):
            vid   = track["video_id"]
            title = track["title"]
            artist= track["artist"]

            # 1. Audio features
            audio = apipe.process_track(vid)

            # 2. Lyrics + sentiment
            sent  = lpipe.analyze_track_lyrics(vid)

            row = {
                "video_id": vid,
                "title":    title,
                "artist":   artist,
                TARGET_COL: mood,
                **{k: audio.get(k, 0) for k in [
                    "tempo","energy","valence","danceability",
                    "loudness","acousticness","speechiness",
                    "instrumentalness","liveness",
                ]},
                "vader_compound":      sent.get("vader_compound",      0.0),
                "vader_pos":           sent.get("vader_pos",           0.0),
                "vader_neg":           sent.get("vader_neg",           0.0),
                "vader_neu":           sent.get("vader_neu",           1.0),
                "transformer_label":   sent.get("transformer_label",   0),
                "transformer_score":   sent.get("transformer_score",   0.5),
                "lyrics_raw":          sent.get("lyrics_raw",          ""),
            }
            all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_csv, index=False)
    logger.info("Dataset saved → %s  (%d rows)", out_csv, len(df))
    return df


def load_dataset(csv_path: str = DATASET_CSV) -> pd.DataFrame:
    """Load an existing feature CSV. Raises FileNotFoundError if missing."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Run build_dataset() first."
        )
    return pd.read_csv(csv_path)


if __name__ == "__main__":
    # Example: build a 4-class dataset
    PLAYLISTS = [
        ("https://music.youtube.com/playlist?list=PLenergetic", "energetic"),
        ("https://music.youtube.com/playlist?list=PLhappy",     "happy"),
        ("https://music.youtube.com/playlist?list=PLsad",       "sad"),
        ("https://music.youtube.com/playlist?list=PLchill",     "chill"),
    ]
    urls, labels = zip(*PLAYLISTS)
    build_dataset(list(urls), list(labels), max_tracks=50)