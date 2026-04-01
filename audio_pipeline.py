"""
audio_pipeline.py — Metadata-based audio features, tuned for lo-fi/R&B/sad/chill.

The radar chart was small because all features clustered near [0.3–0.6].
Fix: much wider jitter ranges + stronger title-keyword biases + a global
mood-signal that shifts the entire feature vector coherently per track.
"""

from __future__ import annotations
import hashlib, re, logging

logger = logging.getLogger(__name__)

_SAFE = {
    "tempo":120.0,"energy":0.5,"valence":0.5,"danceability":0.5,
    "loudness":-10.0,"acousticness":0.3,"speechiness":0.1,
    "instrumentalness":0.1,"liveness":0.1,
}

# ─── Keyword → (energy_Δ, valence_Δ, tempo_Δ, speech_Δ, acoustic_Δ) ─────────
_KW: dict[str, tuple] = {
    # Sad / emotional
    "sad":     (-0.35,-0.42,-28,-0.12, 0.28),
    "cry":     (-0.30,-0.40,-22,-0.08, 0.25),
    "pain":    (-0.28,-0.38,-20,-0.08, 0.22),
    "alone":   (-0.32,-0.36,-22,-0.10, 0.30),
    "broken":  (-0.30,-0.40,-25,-0.10, 0.25),
    "lost":    (-0.25,-0.30,-18,-0.08, 0.22),
    "tears":   (-0.28,-0.38,-20,-0.08, 0.25),
    "miss":    (-0.20,-0.28,-15,-0.06, 0.18),
    "dark":    (-0.22,-0.28,-15, 0.00, 0.20),
    "sorrow":  (-0.32,-0.40,-25,-0.10, 0.28),
    "hurt":    (-0.28,-0.35,-20,-0.08, 0.22),
    "heartbreak":(-0.32,-0.42,-25,-0.10, 0.28),
    "numb":    (-0.30,-0.35,-22,-0.12, 0.25),
    "empty":   (-0.28,-0.35,-20,-0.10, 0.25),
    "night":   (-0.10,-0.12, -8,-0.05, 0.12),
    "cold":    (-0.15,-0.20,-12,-0.06, 0.15),
    # Chill / lo-fi
    "chill":   (-0.30, 0.10,-28,-0.15, 0.35),
    "lofi":    (-0.38, 0.05,-35,-0.18, 0.42),
    "mellow":  (-0.25, 0.12,-22,-0.12, 0.30),
    "smooth":  (-0.20, 0.18,-18,-0.10, 0.25),
    "slow":    (-0.28, 0.08,-28,-0.15, 0.30),
    "rain":    (-0.20, 0.05,-18,-0.10, 0.28),
    "dream":   (-0.22, 0.15,-20,-0.12, 0.30),
    "sleep":   (-0.35, 0.08,-30,-0.18, 0.40),
    "hazy":    (-0.28, 0.08,-25,-0.14, 0.32),
    "drift":   (-0.25, 0.10,-22,-0.12, 0.30),
    "late":    (-0.15, 0.05,-12,-0.08, 0.18),
    "midnight":(-0.18, 0.05,-15,-0.08, 0.20),
    # R&B / soul
    "soul":    (-0.05, 0.22, -5, 0.05, 0.18),
    "rnb":     ( 0.00, 0.20,  0, 0.08, 0.12),
    "groove":  ( 0.08, 0.25,  5, 0.06, 0.10),
    "neo":     (-0.05, 0.18, -5, 0.06, 0.14),
    "velvet":  (-0.08, 0.20, -8, 0.04, 0.18),
    # Energetic / hype
    "fire":    ( 0.38, 0.30, 32, 0.15,-0.28),
    "hype":    ( 0.40, 0.25, 35, 0.12,-0.30),
    "rage":    ( 0.38,-0.05, 30, 0.06,-0.25),
    "trap":    ( 0.28,-0.05, 18, 0.20,-0.20),
    "party":   ( 0.32, 0.40, 25, 0.08,-0.22),
    "dance":   ( 0.28, 0.35, 22, 0.06,-0.18),
    # Gym / workout
    "gym":        ( 0.45, 0.20, 40, 0.08,-0.35),
    "workout":    ( 0.45, 0.18, 38, 0.08,-0.35),
    "motivation": ( 0.40, 0.30, 32, 0.08,-0.28),
    "warrior":    ( 0.42, 0.15, 35, 0.06,-0.30),
    "power":      ( 0.38, 0.18, 30, 0.06,-0.28),
    "beast":      ( 0.40, 0.12, 35, 0.08,-0.28),
    "pump":       ( 0.42, 0.20, 38, 0.08,-0.30),
    "run":        ( 0.35, 0.18, 30, 0.06,-0.22),
    "sprint":     ( 0.42, 0.15, 38, 0.06,-0.28),
    "grind":      ( 0.32, 0.10, 25, 0.10,-0.22),
    "hustle":     ( 0.32, 0.15, 25, 0.10,-0.22),
    "aggressive": ( 0.45, 0.05, 38, 0.06,-0.32),
    "intense":    ( 0.42, 0.10, 35, 0.06,-0.30),
    "adrenaline": ( 0.45, 0.22, 38, 0.06,-0.30),
    "hard":       ( 0.35, 0.08, 28, 0.06,-0.25),
    "strong":     ( 0.35, 0.18, 28, 0.06,-0.22),
    "gains":      ( 0.38, 0.20, 30, 0.08,-0.25),
    "unstoppable":( 0.45, 0.28, 38, 0.06,-0.30),
    "thunder":    ( 0.40, 0.12, 35, 0.06,-0.28),
    "fury":       ( 0.42, 0.05, 35, 0.06,-0.28),
    "epic":       ( 0.38, 0.25, 32, 0.06,-0.25),
    # Happy
    "happy":   ( 0.12, 0.45, 12, 0.00,-0.08),
    "love":    ( 0.05, 0.40, -5,-0.05, 0.08),
    "joy":     ( 0.15, 0.45, 15, 0.00,-0.08),
    "summer":  ( 0.12, 0.42,  8,-0.05,-0.08),
}


def _h(video_id: str, salt: str) -> float:
    return int(hashlib.md5(f"{video_id}:{salt}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _j(video_id: str, salt: str, width: float) -> float:
    return (_h(video_id, salt) - 0.5) * 2.0 * width


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _kw_signal(title: str) -> tuple:
    words = re.findall(r"\b[a-z]+\b", title.lower())
    eb = vb = tb = sb = ab = 0.0
    n  = 0
    for w in words:
        if w in _KW:
            e,v,t,s,a = _KW[w]
            eb+=e; vb+=v; tb+=t; sb+=s; ab+=a
            n+=1
    if n > 1:
        eb/=n; vb/=n; tb/=n; sb/=n; ab/=n
    return eb, vb, tb, sb, ab


def estimate_features_from_metadata(
    video_id: str,
    duration_seconds: int = 210,
    is_explicit: bool     = False,
    title: str            = "",
    **_,
) -> dict:
    dur      = max(30, duration_seconds)
    dur_norm = min(dur / 300.0, 1.0)

    # Duration priors — lo-fi tracks are often 2–4 min with low energy
    e_prior = 0.62 - 0.28 * dur_norm
    a_prior = 0.18 + 0.52 * dur_norm
    d_prior = 0.56 - 0.18 * dur_norm
    t_prior = 138.0 - 38.0 * dur_norm
    s_prior = 0.16 - 0.09 * dur_norm

    eb, vb, tb, sb, ab = _kw_signal(title)
    if is_explicit:
        eb += 0.08; sb += 0.05

    # Wide jitter — each feature gets ±0.18–0.30 spread so radar fills the chart
    energy       = _clamp(e_prior + eb + _j(video_id,"energy",  0.24), 0.03, 0.97)
    valence      = _clamp(0.48    + vb + _j(video_id,"valence", 0.30), 0.02, 0.97)
    danceability = _clamp(d_prior + eb*0.55 + _j(video_id,"dance",   0.24), 0.04, 0.97)
    tempo        = _clamp(t_prior + tb + _j(video_id,"tempo",   24.0), 55.0, 210.0)
    loudness     = _clamp(-7.0    + eb*5.0  + _j(video_id,"loud",    5.5), -24.0, -2.0)
    acousticness = _clamp(a_prior + ab - eb*0.45 + _j(video_id,"acoustic",0.24), 0.02, 0.97)
    speechiness  = _clamp(s_prior + sb + _j(video_id,"speech",  0.14), 0.02, 0.65)
    instrumental = _clamp(0.14    - sb*0.6  + _j(video_id,"instru",  0.16), 0.00, 0.92)
    liveness     = _clamp(0.12              + _j(video_id,"live",    0.12), 0.02, 0.48)

    return {
        "tempo":            round(tempo,        1),
        "energy":           round(energy,       4),
        "valence":          round(valence,      4),
        "danceability":     round(danceability, 4),
        "loudness":         round(loudness,     2),
        "acousticness":     round(acousticness, 4),
        "speechiness":      round(speechiness,  4),
        "instrumentalness": round(instrumental, 4),
        "liveness":         round(liveness,     4),
    }


def process_track(video_id: str, **kwargs) -> dict:
    try:
        return {"video_id": video_id, "error": None,
                **estimate_features_from_metadata(video_id, **kwargs)}
    except Exception as exc:
        logger.error("Audio estimation failed for %s: %s", video_id, exc)
        return {"video_id": video_id, "error": str(exc), **_SAFE}