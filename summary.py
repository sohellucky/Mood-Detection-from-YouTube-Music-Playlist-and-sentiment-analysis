"""
summary.py — Human-readable prediction formatter for single track and playlist results.
"""

from __future__ import annotations
from typing import Optional
from constants import MOOD_COLOURS


MOOD_EMOJI = {
    "energetic": "⚡",
    "happy":     "😊",
    "sad":       "😢",
    "chill":     "😌",
}

MOOD_DESCRIPTION = {
    "energetic": "High-energy, fast-paced, great for workouts or hype sessions.",
    "happy":     "Upbeat and positive vibes — perfect for lifting your mood.",
    "sad":       "Melancholic and introspective, low valence tracks.",
    "chill":     "Relaxed and calm — ideal for studying or winding down.",
}


def format_track_prediction(result: dict, title: str = "", artist: str = "") -> str:
    """
    Render a single-track prediction dict as a human-readable string.

    Args:
        result:  Output from predict.predict_track()
        title:   Optional track title for display
        artist:  Optional artist name for display
    """
    mood   = result.get("mood", "unknown")
    probs  = result.get("probabilities", {})
    audio  = result.get("audio_features", {})
    sent   = result.get("sentiment_features", {})
    emoji  = MOOD_EMOJI.get(mood, "🎵")
    desc   = MOOD_DESCRIPTION.get(mood, "")

    header = f"{emoji} Mood Prediction: {mood.upper()}"
    if title:
        header = f'"{title}"' + (f" — {artist}" if artist else "") + f"\n{header}"

    prob_lines = "\n".join(
        f"  {'→' if m == mood else ' '} {m:<12} {p * 100:.1f}%"
        for m, p in sorted(probs.items(), key=lambda x: -x[1])
    )

    af = audio
    sf = sent
    transformer_label = "POSITIVE" if sf.get("transformer_label") == 1 else "NEGATIVE"

    lines = [
        header,
        "",
        desc,
        "",
        "── Probabilities ──────────────────",
        prob_lines,
        "",
        "── Audio Features ─────────────────",
        f"  Tempo:            {af.get('tempo', 0):.1f} BPM",
        f"  Energy:           {af.get('energy', 0):.3f}",
        f"  Valence:          {af.get('valence', 0):.3f}",
        f"  Danceability:     {af.get('danceability', 0):.3f}",
        f"  Loudness:         {af.get('loudness', 0):.1f} dB",
        f"  Acousticness:     {af.get('acousticness', 0):.3f}",
        f"  Speechiness:      {af.get('speechiness', 0):.3f}",
        f"  Instrumentalness: {af.get('instrumentalness', 0):.3f}",
        f"  Liveness:         {af.get('liveness', 0):.3f}",
        "",
        "── Lyrics Sentiment ───────────────",
        f"  VADER Compound:   {sf.get('vader_compound', 0):.3f}",
        f"  VADER pos/neg/neu:{sf.get('vader_pos',0):.2f} / "
        f"{sf.get('vader_neg',0):.2f} / {sf.get('vader_neu',0):.2f}",
        f"  Transformer:      {transformer_label} "
        f"({sf.get('transformer_score',0):.3f} confidence)",
    ]
    return "\n".join(lines)


def format_playlist_summary(
    tracks: list[dict],
    dominant_mood: str,
    avg_tempo: float,
    mood_counts: dict,
) -> str:
    """
    Render a playlist-level summary as a human-readable string.

    Args:
        tracks:        List of per-track prediction dicts.
        dominant_mood: Most common mood label.
        avg_tempo:     Mean tempo across all tracks.
        mood_counts:   Dict of {mood: count}.
    """
    emoji = MOOD_EMOJI.get(dominant_mood, "🎵")
    desc  = MOOD_DESCRIPTION.get(dominant_mood, "")

    mood_dist = "\n".join(
        f"  {MOOD_EMOJI.get(m,'🎵')} {m:<12} {c} track{'s' if c != 1 else ''}"
        for m, c in sorted(mood_counts.items(), key=lambda x: -x[1])
    )

    lines = [
        f"🎧 Playlist Mood Analysis",
        f"",
        f"  Dominant Mood : {emoji} {dominant_mood.upper()}",
        f"  Avg Tempo     : {avg_tempo:.1f} BPM",
        f"  Total Tracks  : {len(tracks)}",
        f"",
        f"── Mood Distribution ──────────────",
        mood_dist,
        f"",
        f"── Dominant Mood Description ──────",
        f"  {desc}",
    ]
    return "\n".join(lines)