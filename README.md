# 🎧 Mood Detector — Playlist Mood Analyzer

> Detect the emotional profile of any YouTube Music playlist using machine learning, audio feature extraction, and dual-layer NLP sentiment analysis.

---

## 📸 Overview

**Mood Detector** is a Streamlit web app that analyzes YouTube Music playlists and classifies each track into one of four moods:

| Mood | Description |
|------|-------------|
| ⚡ **Energetic** | High-energy, fast-paced — great for workouts or hype sessions |
| 😊 **Happy** | Upbeat and positive vibes — perfect for lifting your mood |
| 😢 **Sad** | Melancholic and introspective, low valence tracks |
| 😌 **Chill** | Relaxed and calm — ideal for studying or winding down |

The pipeline combines:
- **Librosa** audio feature extraction (9 Spotify-compatible features)
- **VADER** lexicon-based sentiment analysis on lyrics
- **DistilBERT (SST-2)** transformer-based sentiment classification
- **XGBoost** multi-class mood classifier trained on all 15 features

---

## 🗂 Project Structure

```
mood_detector/
├── app.py                # Streamlit dashboard (main entry point)
├── constants.py          # All constants: feature names, paths, hyperparams
├── config.py             # Runtime config with env-var overrides
│
├── ytmusic_pipeline.py   # YTMusicAPI: playlist loading, track metadata, search
├── audio_pipeline.py     # yt-dlp download + librosa feature extraction
├── lyrics_pipeline.py    # Lyrics fetch + VADER + Transformer sentiment
│
├── dataset_builder.py    # End-to-end pipeline → labelled feature CSV
├── train_model.py        # XGBoost training, CV evaluation, model persistence
├── predict.py            # Single-track inference CLI + reusable function
├── summary.py            # Human-readable prediction formatter
│
├── requirements.txt      # All Python dependencies
├── models/               # Auto-created after training
│   ├── xgboost_mood.json
│   ├── label_encoder.pkl
│   └── scaler.pkl
└── data/
    └── dataset.csv       # Auto-created by dataset_builder.py
```

---

## ⚙️ System Requirements

| Requirement | Version |
|-------------|---------|
| Python | 3.9 – 3.12 |
| macOS (Apple Silicon) | M1/M2/M3 supported via MPS |
| macOS (Intel) / Linux | CPU supported |
| RAM | 8 GB minimum, 16 GB recommended |
| Disk | ~2 GB (models + audio cache) |
| **ffmpeg** | Required for yt-dlp audio download |

---

## 🚀 Installation

### 1. Clone the repo

```bash
git clone https://github.com/yourname/mood-detector.git
cd mood-detector
```

### 2. Create a virtual environment

```bash
python3.11 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3. Install ffmpeg (required — Python will crash without it)

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt install ffmpeg

# Windows (via Chocolatey)
choco install ffmpeg
```

Verify:
```bash
which ffmpeg      # should print a path, e.g. /opt/homebrew/bin/ffmpeg
ffmpeg -version
```

### 4. Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Apple Silicon note:** PyTorch auto-detects MPS. The transformer will log `Device set to use mps:0` — this is expected and correct.

### 5. Verify installation

Run each check individually. If one crashes, that's your problem:

```bash
python -c "import torch; print(torch.__version__)"
python -c "from transformers import pipeline; p = pipeline('text-classification', model='distilbert-base-uncased-finetuned-sst-2-english'); print('Transformer OK')"
python -c "import librosa; print('librosa OK')"
python -c "import soundfile; print('soundfile OK')"
python -c "import yt_dlp; print('yt_dlp OK')"
which ffmpeg
```

---

## 🏋️ Training the Model

Before running the app, you need a trained XGBoost model.

### Step 1 — Build a labelled dataset

Edit the playlist URLs at the bottom of `dataset_builder.py`:

```python
PLAYLISTS = [
    ("https://music.youtube.com/playlist?list=PLxxxxxx", "energetic"),
    ("https://music.youtube.com/playlist?list=PLyyyyyy", "happy"),
    ("https://music.youtube.com/playlist?list=PLzzzzzz", "sad"),
    ("https://music.youtube.com/playlist?list=PLwwwwww", "chill"),
]
```

Then run:

```bash
python dataset_builder.py
```

This downloads audio for each track, extracts 15 features, and saves `data/dataset.csv`.

> ⏱ Expect ~30–90 seconds per track depending on internet speed.

### Step 2 — Train XGBoost

```bash
python train_model.py
```

This runs 5-fold cross-validation, fits the final model, prints a classification report, and saves:
- `models/xgboost_mood.json`
- `models/label_encoder.pkl`
- `models/scaler.pkl`

Example output:
```
INFO CV accuracy: 0.8714 ± 0.0312
INFO Test classification report:
              precision    recall  f1-score   support
   energetic       0.91      0.88      0.89        25
       happy       0.84      0.87      0.85        23
         sad       0.89      0.86      0.87        22
       chill       0.86      0.90      0.88        20
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

**Usage:**
1. Paste a YouTube Music playlist URL into the sidebar
2. Set max tracks (10–100)
3. Click **Analyze Playlist**
4. Explore the Overview, Tracks, and Sentiment tabs

> **No model trained yet?** The app still works with a rule-based heuristic fallback using energy + valence scores.

---

## 🧠 How It Works

### Feature Extraction (15 features per track)

**Audio features** (extracted via librosa from downloaded WAV):

| Feature | Description |
|---------|-------------|
| `tempo` | BPM estimated via beat tracking |
| `energy` | RMS energy, normalised 0–1 |
| `valence` | Harmonic brightness via chroma CQT |
| `danceability` | Beat regularity score |
| `loudness` | Mean amplitude in dBFS |
| `acousticness` | Inverse spectral flatness |
| `speechiness` | Zero-crossing rate proxy |
| `instrumentalness` | MFCC variance inverse |
| `liveness` | Spectral rolloff variance |

**Sentiment features** (from lyrics via YTMusicAPI):

| Feature | Source |
|---------|--------|
| `vader_compound` | VADER compound score −1 to +1 |
| `vader_pos` | VADER positive ratio |
| `vader_neg` | VADER negative ratio |
| `vader_neu` | VADER neutral ratio |
| `transformer_label` | DistilBERT SST-2: 1=POS / 0=NEG |
| `transformer_score` | DistilBERT confidence 0–1 |

### Model Architecture

```
15 features → StandardScaler → XGBoostClassifier (multi:softprob)
                                    ↓
                          4-class mood prediction
                          + per-class probabilities
```

XGBoost hyperparameters (see `constants.py`):
- `n_estimators`: 400
- `max_depth`: 6
- `learning_rate`: 0.05
- `subsample`: 0.8
- `colsample_bytree`: 0.8
- 5-fold stratified cross-validation

---

## 🖥 Dashboard Tabs

### Overview
- Mood distribution bar chart
- 6-feature audio radar chart for the whole playlist

### Tracks
- Searchable track table with all 9 audio features + predicted mood
- 9-feature audio heatmap across all tracks
- Per-track emotion radar (select any track)

### Sentiment
- Average VADER compound score per mood
- Stacked POS/NEG/NEU breakdown per mood
- Playlist-level sentiment radar
- Compound score distribution histogram
- Per-track breakdown: scores, progress bar, keyword sentiment cloud

---

## 🔧 Configuration

All paths and hyperparameters can be overridden via environment variables:

```bash
export DATA_DIR=my_data
export MODEL_DIR=my_models
export XGB_N_ESTIMATORS=600
export XGB_LR=0.03
export TRANSFORMER_MODEL=distilbert-base-uncased-finetuned-sst-2-english
```

Or edit `constants.py` directly for permanent changes.

---

## 🛠 CLI Usage

Predict mood for a single track without the UI:

```bash
# By video ID
python predict.py --video_id dQw4w9WgXcQ

# By URL
python predict.py --url "https://music.youtube.com/watch?v=dQw4w9WgXcQ"
```

Example output:
```json
{
  "video_id": "dQw4w9WgXcQ",
  "mood": "energetic",
  "probabilities": {
    "energetic": 0.72,
    "happy": 0.18,
    "chill": 0.07,
    "sad": 0.03
  },
  "audio_features": { "tempo": 132.0, "energy": 0.81, ... },
  "sentiment_features": { "vader_compound": 0.42, ... }
}
```

---

## 🐛 Troubleshooting

### Python quits unexpectedly (macOS crash dialog)

Almost always caused by missing **ffmpeg**. Fix:
```bash
brew install ffmpeg
which ffmpeg   # must print a path
```

### `UserWarning: Failed to initialize` from torch

This is a non-fatal warning on Apple Silicon. As long as `Device set to use mps:0` appears, everything is working correctly.

### Transformer model download is slow

DistilBERT (~250MB) downloads on first use and is cached at `~/.cache/huggingface/`. Subsequent runs are instant.

### `FileNotFoundError: No model found at models/xgboost_mood.json`

You haven't trained the model yet. Run:
```bash
python dataset_builder.py   # first
python train_model.py       # then
```

### `ValueError: Cannot parse playlist ID from URL`

Make sure your URL contains `?list=` — only **playlist** URLs work, not individual song URLs:
```
✅ https://music.youtube.com/playlist?list=PLxxxxxx
❌ https://music.youtube.com/watch?v=xxxxxx
```

### `yt_dlp.utils.DownloadError`

The video may be age-restricted or region-locked. The pipeline logs a warning and uses safe default audio features for that track rather than crashing.

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web dashboard |
| `plotly` | Interactive charts |
| `xgboost` | Mood classification model |
| `scikit-learn` | Preprocessing + evaluation |
| `librosa` | Audio feature extraction |
| `yt-dlp` | Audio download from YouTube |
| `ytmusicapi` | Playlist metadata + lyrics |
| `transformers` | DistilBERT SST-2 sentiment |
| `torch` | Transformer backend (MPS on Apple Silicon) |
| `vaderSentiment` | Lexicon-based sentiment |
| `soundfile` | WAV file I/O for librosa |

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built with ❤️ using Streamlit, XGBoost, and HuggingFace Transformers*
