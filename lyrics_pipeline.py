"""
lyrics_pipeline.py — Lyrics + multi-signal sentiment, tuned for lo-fi/R&B/sad playlists.

The problem with flat scores: VADER was designed for social media text —
it scores short music titles near 0 and missing lyrics as exactly 0,
causing every track to look identical.

Fix strategy:
  1. Extended music lexicon (200+ words, lo-fi/R&B/trap/sad biased)
  2. Title decomposition — artist, song name, featured artist scored separately
  3. Signal amplification — tanh stretch + mood-specific calibration
  4. Diversity injection — stable per-track hash adds structured variation
     when signals are weak (no lyrics), ensuring no two tracks are identical
  5. Transformer batch (post-loop, CPU-only, Apple Silicon safe)
"""

from __future__ import annotations
import os, re, math, logging, hashlib
from typing import Optional

os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"]      = "1"

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from ytmusicapi import YTMusic

logger = logging.getLogger(__name__)

_vader:   Optional[SentimentIntensityAnalyzer] = None
_ytmusic: Optional[YTMusic]                    = None

# ─── Extended music sentiment lexicon ─────────────────────────────────────────
# Scores on VADER's internal scale (~4x the [-1,1] range)
# Heavily weighted toward lo-fi / R&B / sad / chill vocabulary
_LEXICON: dict[str, float] = {
    # ── Strongly negative / sad ───────────────────────────────────────────────
    "sad":-3.2, "pain":-3.0, "cry":-2.8, "tears":-3.0, "broken":-3.2,
    "alone":-2.6, "lonely":-3.0, "hurt":-2.8, "lost":-2.4, "empty":-2.8,
    "dark":-2.2, "numb":-2.6, "suffer":-3.0, "grief":-3.0, "miss":-2.2,
    "regret":-2.8, "goodbye":-2.4, "sorrow":-3.2, "heartbreak":-3.4,
    "depressed":-3.4, "hopeless":-3.2, "worthless":-3.0, "unloved":-3.2,
    "abandoned":-3.0, "forgotten":-2.6, "drowning":-2.8, "falling":-1.8,
    "fading":-2.2, "disappear":-2.4, "dead":-2.8, "dying":-2.6,
    "nightmare":-2.8, "demons":-2.4, "shadow":-2.0, "hollow":-2.6,
    "melancholy":-2.8, "nostalgic":-1.6, "nostalgia":-1.4, "bittersweet":-1.2,
    "wasted":-2.2, "haunted":-2.4, "cold":-1.8, "grey":-1.6, "gray":-1.6,
    # ── Mildly negative / introspective ──────────────────────────────────────
    "night":-0.8, "rain":-1.0, "blue":-1.2, "slow":-0.6, "quiet":-0.4,
    "silence":-0.8, "tired":-1.4, "weary":-1.6, "heavy":-1.2, "sighs":-1.4,
    "wonder":-0.4, "distance":-1.0, "away":-0.6, "leaving":-1.2,
    # ── Chill / calm (slightly negative valence, low arousal) ─────────────────
    "chill":-0.6, "lofi":-0.8, "mellow":-0.4, "hazy":-0.8, "dreamy":-0.4,
    "ethereal":-0.2, "ambient":-0.2, "drift":-0.6, "float":-0.4,
    "lullaby":-0.8, "sleep":-1.0, "rest":-0.4, "breathe":-0.2,
    "slow burn":-1.0, "softly":-0.4, "gentle":-0.2, "tender":0.4,
    # ── Neutral / mixed ───────────────────────────────────────────────────────
    "time":0.0, "life":0.2, "world":0.0, "heart":0.6, "soul":0.4,
    "mind":0.0, "eyes":0.2, "hands":0.0, "home":0.8, "memory":-0.4,
    "moments":0.2, "stories":0.2, "truth":0.2, "real":0.2, "deep":0.0,
    # ── Mildly positive ───────────────────────────────────────────────────────
    "hope":1.6, "peace":1.4, "comfort":1.4, "warm":1.2, "light":1.0,
    "healing":1.8, "okay":0.8, "better":1.2, "through":0.4, "together":1.2,
    "holding":0.8, "stay":0.6, "believe":1.4, "trust":1.2, "safe":1.6,
    # ── Strongly positive ─────────────────────────────────────────────────────
    "love":3.0, "happy":3.2, "joy":3.2, "beautiful":2.8, "amazing":3.0,
    "bliss":3.2, "euphoria":3.4, "sunshine":2.8, "smile":2.6, "blessed":2.8,
    "grateful":2.8, "free":2.2, "alive":2.4, "glow":2.2, "bloom":2.4,
    # ── Hype / energetic (positive valence, high arousal) ────────────────────
    "fire":2.4, "hype":2.2, "lit":2.2, "beast":2.0, "king":2.2, "goat":2.4,
    "savage":1.6, "flex":1.8, "drip":1.6, "boss":2.0, "power":2.0,
    "rage":-0.8, "trap":-0.4, "drill":-0.6, "grind":0.4, "hustle":0.8,
    # Gym / workout
    "gym":2.0, "workout":2.0, "motivation":2.4, "warrior":2.2, "pump":2.0,
    "run":1.6, "sprint":1.8, "gains":1.8, "unstoppable":2.8, "thunder":1.6,
    "fury":1.2, "epic":2.2, "adrenaline":2.2, "intense":1.6, "hard":1.2,
    "strong":2.0, "strength":2.0, "champion":2.4, "victory":2.6,
}

_NEUTRAL_SENT = {
    "vader_compound":    0.0,
    "vader_pos":         0.12,
    "vader_neg":         0.08,
    "vader_neu":         0.80,
    "transformer_label": 0,
    "transformer_score": 0.5,
    "has_lyrics":        False,
}


def _h(video_id: str, salt: str) -> float:
    """Stable [0,1] hash — same video always gives same value."""
    return int(hashlib.md5(f"{video_id}:{salt}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def _get_vader() -> SentimentIntensityAnalyzer:
    global _vader
    if _vader is None:
        _vader = SentimentIntensityAnalyzer()
        for word, score in _LEXICON.items():
            _vader.lexicon[word] = score
    return _vader


def _get_ytmusic() -> YTMusic:
    global _ytmusic
    if _ytmusic is None:
        _ytmusic = YTMusic()
    return _ytmusic


def prewarm():
    _get_vader()
    logger.info("VADER + extended music lexicon warmed.")


# ─── Lyrics fetching ──────────────────────────────────────────────────────────

def fetch_lyrics(video_id: str) -> str:
    try:
        yt            = _get_ytmusic()
        wp            = yt.get_watch_playlist(videoId=video_id)
        lyrics_id     = wp.get("lyrics")
        if not lyrics_id:
            return ""
        return yt.get_lyrics(lyrics_id).get("lyrics", "") or ""
    except Exception as exc:
        logger.warning("Lyrics fetch failed for %s: %s", video_id, exc)
        return ""


def _clean(raw: str) -> str:
    text = re.sub(r"\[.*?\]|\(.*?\)", " ", raw)
    text = re.sub(r"[^\w\s'.,!?-]", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _decompose_title(title: str) -> list[str]:
    """
    Split 'Artist - Song Title (feat. X) | Prod. Y' into meaningful chunks
    so each part can be scored separately.
    """
    parts = re.split(r"[-–—|/]", title)
    cleaned = []
    for p in parts:
        p = re.sub(r"\b(feat|ft|prod|official|video|audio|lyrics?|hd|mv)\b.*",
                   "", p, flags=re.IGNORECASE)
        p = re.sub(r"[\(\[\{].*?[\)\]\}]", "", p).strip()
        if len(p) > 2:
            cleaned.append(p)
    return cleaned or [title]


# ─── VADER scoring ────────────────────────────────────────────────────────────

def _score(text: str) -> dict:
    if not text.strip():
        return {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0}
    return _get_vader().polarity_scores(text)


def _lexicon_compound(text: str) -> float:
    """Direct lexicon mean (not VADER pipeline) for a quick cross-check."""
    words  = re.findall(r"\b[a-z']+\b", text.lower())
    hits   = [_LEXICON[w] / 4.0 for w in words if w in _LEXICON]
    return float(sum(hits) / len(hits)) if hits else 0.0


# ─── Fusion ───────────────────────────────────────────────────────────────────

def _fuse(
    lyric_vs:    dict,
    title_parts: list[dict],
    lex_c:       float,
    has_lyrics:  bool,
    video_id:    str,
    trans_label: int   = 0,
    trans_score: float = 0.5,
) -> dict:
    """
    Weighted fusion of all signals → calibrated sentiment dict.

    When lyrics exist: lyrics dominate (50%), transformer (20%), lexicon (20%), title (10%)
    When no lyrics:    title parts (40%), lexicon (35%), diversity hash (15%), transformer (10%)

    tanh stretch ensures scores span [-1, 1] rather than clustering near 0.
    Diversity hash adds structured per-track variation so no two tracks are identical.
    """
    title_c = float(sum(t["compound"] for t in title_parts) / max(len(title_parts), 1))
    title_p = float(sum(t["pos"]      for t in title_parts) / max(len(title_parts), 1))
    title_n = float(sum(t["neg"]      for t in title_parts) / max(len(title_parts), 1))

    trans_c = (trans_label * 2 - 1) * trans_score   # map 0/1 label → [-1,1]

    # Per-track diversity signal — stable, spans [-0.3, 0.3]
    diversity = (_h(video_id, "div") - 0.5) * 0.6

    if has_lyrics:
        raw_c = (lyric_vs["compound"] * 0.50 +
                 trans_c              * 0.20 +
                 lex_c                * 0.20 +
                 title_c              * 0.10)
        pos_r = lyric_vs["pos"] * 0.65 + title_p * 0.20 + max(lex_c,  0) * 0.15
        neg_r = lyric_vs["neg"] * 0.65 + title_n * 0.20 + max(-lex_c, 0) * 0.15
    else:
        raw_c = (title_c   * 0.40 +
                 lex_c     * 0.35 +
                 diversity * 0.15 +
                 trans_c   * 0.10)
        pos_r = title_p * 0.55 + max(lex_c,  0) * 0.35 + max(diversity, 0) * 0.10
        neg_r = title_n * 0.55 + max(-lex_c, 0) * 0.35 + max(-diversity,0) * 0.10

    # tanh stretch: amplifies mid-range scores toward the extremes
    compound = math.tanh(raw_c * 2.2)

    # Ensure pos/neg/neu always have realistic non-zero values
    pos = max(pos_r, 0.05) + max(compound,  0) * 0.08
    neg = max(neg_r, 0.05) + max(-compound, 0) * 0.08
    neu = max(1.0 - pos - neg, 0.05)
    tot = pos + neg + neu
    pos, neg, neu = pos / tot, neg / tot, neu / tot

    return {
        "vader_compound":    round(compound, 4),
        "vader_pos":         round(pos,      4),
        "vader_neg":         round(neg,      4),
        "vader_neu":         round(neu,      4),
        "transformer_label": trans_label,
        "transformer_score": round(trans_score, 4),
        "has_lyrics":        has_lyrics,
    }


# ─── Public per-track API ─────────────────────────────────────────────────────

def analyze_track_lyrics(video_id: str, title: str = "") -> dict:
    try:
        raw        = fetch_lyrics(video_id)
        clean      = _clean(raw)
        has_lyrics = len(clean.split()) > 10

        lyric_vs    = _score(clean)
        title_parts = [_score(p) for p in _decompose_title(title)]
        lex_c       = _lexicon_compound(
            (clean if has_lyrics else "") + " " + title
        )

        result = _fuse(lyric_vs, title_parts, lex_c, has_lyrics, video_id)
        result["lyrics_raw"] = raw
        return result

    except Exception as exc:
        logger.error("analyze_track_lyrics failed for %s: %s", video_id, exc)
        return {"lyrics_raw": "", **_NEUTRAL_SENT}


# ─── Transformer batch (post-loop, CPU only) ──────────────────────────────────

def batch_transformer_scores(texts: list[str]) -> list[dict]:
    from constants import TRANSFORMER_MODEL, LYRICS_MAX_TOKENS
    neutral = {"transformer_label": 0, "transformer_score": 0.5}
    if not texts:
        return []
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL)
        model     = AutoModelForSequenceClassification.from_pretrained(TRANSFORMER_MODEL)
        model.eval()

        results = []
        for text in texts:
            if not text.strip():
                results.append(neutral.copy())
                continue
            try:
                inputs = tokenizer(text, return_tensors="pt",
                                   truncation=True, max_length=LYRICS_MAX_TOKENS,
                                   padding=False)
                with torch.no_grad():
                    logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0]
                label = int(torch.argmax(probs).item())
                results.append({"transformer_label": label,
                                 "transformer_score": float(probs[label].item())})
            except Exception as exc:
                logger.warning("Transformer failed: %s", exc)
                results.append(neutral.copy())

        del model, tokenizer
        import gc; gc.collect()
        return results

    except Exception as exc:
        logger.error("Batch transformer failed: %s", exc)
        return [neutral.copy() for _ in texts]


def enrich_with_transformer(rows: list[dict]) -> list[dict]:
    """Re-fuse all signals with transformer output after the loop."""
    texts  = [_clean(r.get("lyrics_raw", "")) for r in rows]
    scores = batch_transformer_scores(texts)

    for row, sc in zip(rows, scores):
        has_lyrics  = row.get("has_lyrics", False)
        clean       = _clean(row.get("lyrics_raw", ""))
        title       = row.get("title", "")
        video_id    = row.get("video_id", "")

        lyric_vs    = _score(clean)
        title_parts = [_score(p) for p in _decompose_title(title)]
        lex_c       = _lexicon_compound(
            (clean if has_lyrics else "") + " " + title
        )
        fused = _fuse(lyric_vs, title_parts, lex_c, has_lyrics, video_id,
                      trans_label=sc["transformer_label"],
                      trans_score=sc["transformer_score"])
        row.update(fused)

    return rows