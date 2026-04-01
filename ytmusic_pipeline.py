"""
ytmusic_pipeline.py — YTMusicAPI helpers: playlist parsing, track metadata, search.
"""

from __future__ import annotations
import logging
import re
from typing import Optional
from ytmusicapi import YTMusic

logger = logging.getLogger(__name__)

_ytmusic: Optional[YTMusic] = None


def _get_ytmusic() -> YTMusic:
    global _ytmusic
    if _ytmusic is None:
        _ytmusic = YTMusic()
    return _ytmusic


# ─── Playlist ID extraction ───────────────────────────────────────────────────

def extract_playlist_id(url: str) -> Optional[str]:
    """
    Accepts full YouTube Music playlist URLs and returns the playlist ID.
    e.g. https://music.youtube.com/playlist?list=PLxxxxxx  → PLxxxxxx
    """
    match = re.search(r"[?&]list=([A-Za-z0-9_-]+)", url)
    return match.group(1) if match else None


# ─── Playlist loading ─────────────────────────────────────────────────────────

def load_playlist(playlist_url: str, max_tracks: int = 50) -> list[dict]:
    """
    Fetches up to `max_tracks` tracks from a YouTube Music playlist URL.
    Returns a list of dicts with keys:
        video_id, title, artist, duration_seconds, thumbnail_url
    """
    playlist_id = extract_playlist_id(playlist_url)
    if not playlist_id:
        raise ValueError(f"Cannot parse playlist ID from URL: {playlist_url}")

    yt = _get_ytmusic()
    try:
        playlist = yt.get_playlist(playlist_id, limit=max_tracks)
    except Exception as exc:
        raise RuntimeError(f"YTMusic API error: {exc}") from exc

    tracks: list[dict] = []
    for item in playlist.get("tracks", [])[:max_tracks]:
        try:
            video_id = item.get("videoId", "")
            title    = item.get("title", "Unknown")

            # Artist(s) — ytmusicapi returns a list of artist dicts
            artists = item.get("artists") or []
            artist  = ", ".join(a.get("name", "") for a in artists) or "Unknown"

            # Duration — comes as "m:ss" string
            raw_dur  = item.get("duration", "0:00")
            dur_secs = _parse_duration(raw_dur)

            # Thumbnail
            thumbs = item.get("thumbnails") or []
            thumb  = thumbs[-1]["url"] if thumbs else ""

            tracks.append({
                "video_id":         video_id,
                "title":            title,
                "artist":           artist,
                "duration_seconds": dur_secs,
                "thumbnail_url":    thumb,
            })
        except Exception as exc:
            logger.warning("Skipping track due to parse error: %s", exc)

    return tracks


def _parse_duration(duration_str: str) -> int:
    """Convert 'mm:ss' or 'h:mm:ss' to total seconds."""
    parts = duration_str.split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
        elif len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        pass
    return 0


# ─── Search ───────────────────────────────────────────────────────────────────

def search_tracks(query: str, limit: int = 10) -> list[dict]:
    """
    Search YTMusic for tracks matching `query`.
    Returns list of dicts with video_id, title, artist.
    """
    yt      = _get_ytmusic()
    results = yt.search(query, filter="songs", limit=limit)
    tracks  = []
    for r in results:
        tracks.append({
            "video_id": r.get("videoId", ""),
            "title":    r.get("title",   "Unknown"),
            "artist":   ", ".join(
                a.get("name", "") for a in (r.get("artists") or [])
            ),
        })
    return tracks


# ─── Single track metadata ────────────────────────────────────────────────────

def get_track_metadata(video_id: str) -> dict:
    """Return metadata dict for a single video_id."""
    yt    = _get_ytmusic()
    info  = yt.get_song(video_id)
    vmr   = info.get("videoDetails", {})
    return {
        "video_id": video_id,
        "title":    vmr.get("title",  "Unknown"),
        "artist":   vmr.get("author", "Unknown"),
        "duration_seconds": int(vmr.get("lengthSeconds", 0)),
    }