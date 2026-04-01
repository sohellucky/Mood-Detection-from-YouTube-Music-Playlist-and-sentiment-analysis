"""
app.py — Streamlit Playlist Mood Analyzer
Wired to: ytmusic_pipeline, audio_pipeline, lyrics_pipeline, predict, summary
"""

from __future__ import annotations
import os
import pickle
import logging
import numpy  as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express       as px
from collections            import Counter
from xgboost                import XGBClassifier

from constants  import (FEATURE_COLS, MODEL_PATH, LABEL_ENC_PATH,
                        SCALER_PATH, MOOD_COLOURS, MOOD_LABELS)
from config     import cfg
import ytmusic_pipeline as ytpipe
import audio_pipeline   as apipe
import lyrics_pipeline  as lpipe
import summary          as summ

logger = logging.getLogger(__name__)

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mood Detector",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d1117;
    color: #e6edf3;
}
h1,h2,h3 { font-family: 'DM Serif Display', serif; }

section[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
section[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

div[data-testid="metric-container"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1rem 1.4rem;
}

.stTabs [data-baseweb="tab-list"]  { gap: 2px; border-bottom: 1px solid #30363d; }
.stTabs [data-baseweb="tab"]       { background: transparent; color: #8b949e;
                                      padding: .5rem 1.2rem; border-radius: 6px 6px 0 0; }
.stTabs [aria-selected="true"]     { background: #21262d; color: #E05252 !important;
                                      border-bottom: 2px solid #E05252; }

.stButton > button {
    background: #E05252; color: white; border: none;
    border-radius: 8px; font-weight: 600; padding: .55rem 1.6rem;
    width: 100%; transition: background .2s;
}
.stButton > button:hover { background: #c93f3f; }

.kw-tag {
    display: inline-block;
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 2px 8px;
    margin: 2px;
    font-size: .8rem;
}
</style>
""", unsafe_allow_html=True)

_PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="#e6edf3",
    font_family="DM Sans",
    margin=dict(t=36, b=36, l=36, r=36),
    title_font_size=12,
    title_font_color="#8b949e",
)


# ─── Cached model loading ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_artifacts():
    if not os.path.exists(MODEL_PATH):
        return None, None, None
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    with open(LABEL_ENC_PATH, "rb") as f:
        le = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, le, scaler


def _predict_row(feature_row: dict, model, le, scaler) -> tuple[str, dict]:
    X        = np.array([[feature_row[f] for f in FEATURE_COLS]])
    X_scaled = scaler.transform(X)
    proba    = model.predict_proba(X_scaled)[0]
    idx      = int(np.argmax(proba))
    mood     = le.inverse_transform([idx])[0]
    probs    = {label: float(p) for label, p in zip(le.classes_, proba)}
    return mood, probs


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎧 **Mood**\n# *Detector*")
    st.markdown("---")
    playlist_url = st.text_input(
        "PLAYLIST URL",
        placeholder="https://music.youtube.com/playlist?list=...",
    )
    max_tracks  = st.slider("MAX TRACKS", min_value=10, max_value=100, value=40, step=5)
    analyze_btn = st.button("Analyze Playlist")
    st.markdown("---")
    st.caption("Streamlit · Plotly · ML Mood Detection")
    st.caption("XGBoost · Spotify API · YTMusic API")
    st.caption("VADER Sentiment Analysis")

# ─── Header ───────────────────────────────────────────────────────────────────
st.title("🎧 Playlist Mood Analyzer")
st.caption("Detect the emotional profile of a playlist using machine learning and audio features.")

# ─── Session state ────────────────────────────────────────────────────────────
if "results_df" not in st.session_state:
    st.session_state["results_df"] = None
if "sent_data"  not in st.session_state:
    st.session_state["sent_data"]  = {}

# ─── Model check ──────────────────────────────────────────────────────────────
model, le, scaler = load_model_artifacts()
model_ready = model is not None

# ─── Analysis ─────────────────────────────────────────────────────────────────
if analyze_btn:
    if not playlist_url.strip():
        st.error("Please enter a YouTube Music playlist URL.")
        st.stop()

    with st.spinner("Loading playlist…"):
        try:
            tracks = ytpipe.load_playlist(playlist_url, max_tracks=max_tracks)
        except Exception as exc:
            st.error(f"Could not load playlist: {exc}")
            st.stop()

    rows      = []
    sent_data = {}

    # Prewarm VADER only — transformer runs as single batch after loop
    lpipe.prewarm()

    prog = st.progress(0, text="Analyzing tracks…")

    for i, track in enumerate(tracks):
        vid    = track["video_id"]
        title  = track["title"]
        artist = track["artist"]

        audio = apipe.process_track(
            vid,
            duration_seconds=track.get("duration_seconds", 210),
            title=title,
        )
        sent  = lpipe.analyze_track_lyrics(vid, title=title)
        sent_data[vid] = sent

        feature_row = {
            "tempo":            audio.get("tempo",            120.0),
            "energy":           audio.get("energy",           0.5),
            "valence":          audio.get("valence",          0.5),
            "danceability":     audio.get("danceability",     0.5),
            "loudness":         audio.get("loudness",         -10.0),
            "acousticness":     audio.get("acousticness",     0.3),
            "speechiness":      audio.get("speechiness",      0.1),
            "instrumentalness": audio.get("instrumentalness", 0.1),
            "liveness":         audio.get("liveness",         0.1),
            "vader_compound":   sent.get("vader_compound",    0.0),
            "vader_pos":        sent.get("vader_pos",         0.0),
            "vader_neg":        sent.get("vader_neg",         0.0),
            "vader_neu":        sent.get("vader_neu",         1.0),
            "transformer_label":sent.get("transformer_label", 0),
            "transformer_score":sent.get("transformer_score", 0.5),
        }

        if model_ready:
            mood, probs = _predict_row(feature_row, model, le, scaler)
        else:
            # Fallback heuristic — title-aware 5-signal classifier
            import re as _re
            e  = feature_row["energy"]
            v  = feature_row["valence"]
            t  = feature_row["tempo"]
            cp = feature_row["vader_compound"]
            ac = feature_row["acousticness"]
            da = feature_row["danceability"]
            tn = t / 200.0
            # Title keyword boosts — override weak audio signals
            _title_lower = title.lower()
            _title_words = set(_re.findall(r"\b[a-z]+\b", _title_lower))
            _ENERGETIC_KW = {"gym","workout","hype","fire","beast","rage","hard","warrior",
                             "power","pump","run","sprint","grind","hustle","motivation",
                             "unstoppable","beast","lit","trap","drill","aggressive","intense",
                             "adrenaline","epic","thunder","fury","attack","strong","gains"}
            _HAPPY_KW     = {"happy","joy","fun","party","celebrate","summer","dance","vibe",
                             "good","smile","shine","bright","positive","upbeat","sunshine"}
            _SAD_KW       = {"sad","pain","cry","tears","broken","alone","lonely","hurt",
                             "lost","empty","dark","numb","sorrow","miss","heartbreak","blue"}
            _CHILL_KW     = {"chill","lofi","lo-fi","mellow","smooth","slow","rain","dream",
                             "sleep","hazy","drift","late","midnight","calm","relax","peaceful"}
            _e_boost = 0.30 if _title_words & _ENERGETIC_KW else 0.0
            _h_boost = 0.25 if _title_words & _HAPPY_KW     else 0.0
            _s_boost = 0.25 if _title_words & _SAD_KW       else 0.0
            _c_boost = 0.25 if _title_words & _CHILL_KW     else 0.0
            # Penalise chill/sad when clear energetic keywords present
            _c_pen = 0.20 if _title_words & _ENERGETIC_KW else 0.0
            _s_pen = 0.15 if _title_words & _ENERGETIC_KW else 0.0
            scores = {
                "energetic": e*0.30 + tn*0.25 + max(cp,0)*0.15 + da*0.10 + (1-ac)*0.05 + _e_boost,
                "happy":     v*0.35 + max(cp,0)*0.25 + da*0.15 + e*0.08 + (1-ac)*0.05 + _h_boost,
                "sad":       (1-v)*0.32 + max(-cp,0)*0.28 + (1-e)*0.15 + ac*0.10 + _s_boost - _s_pen,
                "chill":     (1-e)*0.28 + ac*0.25 + (1-tn)*0.18 + max(v-0.3,0)*0.10 + _c_boost - _c_pen,
            }
            scores = {m: max(s, 0.0) for m, s in scores.items()}
            total = sum(scores.values()) or 1
            probs = {m: s / total for m, s in scores.items()}
            mood  = max(probs, key=probs.get)

        rows.append({
            "video_id": vid,
            "title":    title,
            "artist":   artist,
            "mood":     mood,
            "has_lyrics": sent.get("has_lyrics", False),
            **probs,
            **feature_row,
        })

        prog.progress((i + 1) / len(tracks),
                      text=f"Analyzed {i+1}/{len(tracks)}: {title[:45]}")

    prog.empty()

    # Run transformer on all lyrics in one CPU batch — no per-track torch calls
    with st.spinner("Running transformer sentiment on all tracks…"):
        rows = lpipe.enrich_with_transformer(rows)

    st.session_state["results_df"] = pd.DataFrame(rows)
    st.session_state["sent_data"]  = sent_data
    st.success(f"✅ Done — {len(rows)} tracks analyzed.")

# ─── Dashboard ────────────────────────────────────────────────────────────────
df = st.session_state["results_df"]

if df is not None and not df.empty:
    mood_counts   = Counter(df["mood"])
    dominant_mood = mood_counts.most_common(1)[0][0]
    avg_tempo     = df["tempo"].mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("DOMINANT MOOD", dominant_mood.upper())
    col2.metric("TRACKS",        len(df))
    col3.metric("AVG TEMPO",     f"{avg_tempo:.0f}")

    tab_ov, tab_tr, tab_sent = st.tabs(["Overview", "Tracks", "Sentiment"])

    # ── Overview ──────────────────────────────────────────────────────────────
    with tab_ov:
        c1, c2 = st.columns(2)

        with c1:
            mc  = pd.Series(mood_counts).reindex(MOOD_LABELS, fill_value=0)
            fig = go.Figure(go.Bar(
                x=mc.index, y=mc.values,
                marker_color=[MOOD_COLOURS[m] for m in mc.index],
            ))
            fig.update_layout(title="MOOD DISTRIBUTION", **_PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            radar_f = ["energy","tempo","valence","danceability","loudness","acousticness"]
            means   = []
            for f in radar_f:
                v = float(df[f].mean())
                if f == "tempo":    v = min(v / 200, 1.0)
                elif f == "loudness": v = max((v + 60) / 60, 0.0)
                means.append(v)

            fig = go.Figure(go.Scatterpolar(
                r=means + [means[0]],
                theta=radar_f + [radar_f[0]],
                fill="toself",
                line_color="#5b9ef7",
                fillcolor="rgba(91,158,247,0.2)",
            ))
            fig.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(visible=True, range=[0,1],
                                   color="#8b949e", gridcolor="#30363d"),
                    angularaxis=dict(color="#e6edf3", gridcolor="#30363d"),
                ),
                title="PLAYLIST AUDIO FEATURE RADAR (6 FEATURES)",
                showlegend=False,
                **_PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Tracks ────────────────────────────────────────────────────────────────
    with tab_tr:
        search = st.text_input("Search tracks…", key="track_search")
        disp   = df.copy()
        if search:
            mask = (disp["title"].str.contains(search, case=False, na=False) |
                    disp["artist"].str.contains(search, case=False, na=False))
            disp = disp[mask]

        display_cols = ["title","artist","tempo","energy","valence",
                        "danceability","loudness","acousticness",
                        "speechiness","instrumentalness","liveness","mood"]
        st.write("#### ALL TRACKS")
        st.dataframe(disp[display_cols].reset_index(drop=True),
                     use_container_width=True, height=320)

        # Heatmap
        st.write("#### 9-FEATURE AUDIO HEATMAP (ALL TRACKS)")
        heat_features = ["tempo","energy","valence","danceability","loudness",
                         "acousticness","speechiness","instrumentalness","liveness"]
        heat_df   = df.set_index("title")[heat_features].astype(float)
        heat_norm = (heat_df - heat_df.min()) / (heat_df.max() - heat_df.min() + 1e-9)

        fig = go.Figure(go.Heatmap(
            z=heat_norm.values,
            x=heat_features,
            y=[t[:22] for t in heat_norm.index],
            colorscale=[[0,"#0d1117"],[0.5,"#5b9ef7"],[1,"#E05252"]],
            showscale=True,
            text=[[f"{v:.2f}" for v in row] for row in heat_df.values],
            texttemplate="%{text}",
            textfont_size=8,
        ))
        fig.update_layout(
            height=max(300, 18 * len(df)),
            xaxis_side="top",
            **_PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Per-track radar
        st.write("#### TRACK EMOTION RADAR")
        track_opts = [f"{r['title']} — {r['artist']}" for _, r in df.iterrows()]
        sel_track  = st.selectbox("Select Track", track_opts, key="radar_track")
        sel_row    = df.iloc[track_opts.index(sel_track)]

        radar_f  = ["tempo","energy","valence","danceability",
                    "speechiness","acousticness","loudness",
                    "instrumentalness","liveness"]
        r_vals = []
        for f in radar_f:
            v = float(sel_row[f])
            if f == "tempo":    v = min(v / 200, 1.0)
            elif f == "loudness": v = max((v + 60) / 60, 0.0)
            r_vals.append(v)

        fig = go.Figure(go.Scatterpolar(
            r=r_vals + [r_vals[0]],
            theta=radar_f + [radar_f[0]],
            fill="toself",
            line_color="#E05252",
            fillcolor="rgba(224,82,82,0.15)",
        ))
        fig.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,1],
                                color="#8b949e", gridcolor="#30363d"),
                angularaxis=dict(color="#e6edf3", gridcolor="#30363d"),
            ),
            showlegend=False,
            height=400,
            **_PLOTLY_LAYOUT,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Sentiment ─────────────────────────────────────────────────────────────
    with tab_sent:
        c1, c2 = st.columns(2)

        with c1:
            sent_by_mood = df.groupby("mood")["vader_compound"].mean().reindex(MOOD_LABELS)
            fig = go.Figure(go.Bar(
                x=sent_by_mood.index, y=sent_by_mood.values,
                marker_color=[MOOD_COLOURS[m] for m in sent_by_mood.index],
            ))
            fig.update_layout(
                title="MOOD SENTIMENT SCORES (AVG COMPOUND PER MOOD)",
                yaxis=dict(range=[-1, 1], zeroline=True,
                           zerolinecolor="#30363d", gridcolor="#21262d"),
                **_PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig = go.Figure()
            for label, col, clr in [("Positive","vader_pos","#4ECDC4"),
                                     ("Negative","vader_neg","#E05252"),
                                     ("Neutral", "vader_neu","#E8C547")]:
                vals = df.groupby("mood")[col].mean().reindex(MOOD_LABELS)
                fig.add_trace(go.Bar(name=label, x=vals.index,
                                     y=vals.values, marker_color=clr))
            fig.update_layout(
                barmode="stack",
                title="POS / NEG / NEU BREAKDOWN PER MOOD",
                yaxis=dict(range=[0, 1], gridcolor="#21262d"),
                **_PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            agg = df[["vader_compound","vader_pos","vader_neg",
                       "vader_neu","transformer_score"]].mean()
            rl = ["Compound (abs)","Positive","Negative","Neutral","Diversity"]
            rv = [abs(float(agg["vader_compound"])),
                  float(agg["vader_pos"]),
                  float(agg["vader_neg"]),
                  float(agg["vader_neu"]),
                  float(agg["transformer_score"])]
            fig = go.Figure(go.Scatterpolar(
                r=rv + [rv[0]], theta=rl + [rl[0]],
                fill="toself", line_color="#E8C547",
                fillcolor="rgba(232,197,71,0.15)",
            ))
            fig.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(
                        visible=True, range=[0, 1],
                        tickvals=[0.2, 0.4, 0.6, 0.8, 1.0],
                        color="#8b949e", gridcolor="#30363d",
                        linecolor="#30363d",
                    ),
                    angularaxis=dict(color="#e6edf3", gridcolor="#30363d"),
                ),
                title="PLAYLIST SENTIMENT RADAR",
                showlegend=False,
                **_PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig, use_container_width=True)

        with c4:
            fig = px.histogram(
                df, x="vader_compound", nbins=24,
                range_x=[-1, 1],
                color_discrete_sequence=["#4ECDC4"],
            )
            fig.add_vline(x=0, line_dash="dash",
                          line_color="#8b949e", opacity=0.6)
            fig.update_layout(title="COMPOUND SCORE DISTRIBUTION (ALL TRACKS)",
                              xaxis_title="Compound Score",
                              **_PLOTLY_LAYOUT)
            st.plotly_chart(fig, use_container_width=True)

        # Per-track breakdown
        st.write("#### PER-TRACK SENTIMENT SCORES")
        track_opts2 = [f"{r['title']} — {r['artist']}" for _, r in df.iterrows()]
        sel_t2      = st.selectbox("Select Track", track_opts2, key="sent_track")
        sel_row2    = df.iloc[track_opts2.index(sel_t2)]
        vid2        = sel_row2["video_id"]
        sent_feats  = st.session_state["sent_data"].get(vid2, {})

        cs1, cs2, cs3 = st.columns(3)
        cs1.metric("POSITIVE", f"{sel_row2.get('vader_pos', 0):.2f}")
        cs2.metric("NEGATIVE", f"{sel_row2.get('vader_neg', 0):.2f}")
        cs3.metric("NEUTRAL",  f"{sel_row2.get('vader_neu', 0):.2f}")

        compound = float(sel_row2.get("vader_compound", 0))
        st.write("**Compound Score**")
        st.progress(max(0.0, min(1.0, (compound + 1) / 2)))
        st.caption(f"{compound:.2f}")

        # Keyword cloud from lyrics
        raw_lyrics = sent_feats.get("lyrics_raw", "")
        if raw_lyrics:
            import re
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _sia      = SentimentIntensityAnalyzer()
            stopwords = {"the","and","you","that","for","this","with","but",
                         "are","not","have","was","been","all","they","your"}
            words  = re.findall(r"\b[a-z]{3,}\b", raw_lyrics.lower())
            words  = [w for w in words if w not in stopwords]
            scored = [(w, _sia.polarity_scores(w)["compound"])
                      for w in set(words)
                      if abs(_sia.polarity_scores(w)["compound"]) > 0.1]
            top_kws = sorted(scored, key=lambda x: abs(x[1]), reverse=True)[:8]
            if top_kws:
                tags_html = " ".join(
                    f'<span class="kw-tag" style="color:'
                    f'{"#4ECDC4" if s>0 else "#E05252" if s<0 else "#8b949e"}">'
                    f'{w}</span>'
                    for w, s in top_kws
                )
                st.write("**KEYWORD SENTIMENT CLOUD**")
                st.markdown(tags_html, unsafe_allow_html=True)

else:
    st.info("Enter a YouTube Music playlist URL in the sidebar and click **Analyze Playlist** to begin.")