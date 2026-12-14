# Voice Emotion Recognition (Speech Emotion Recognition - SER)

A deep learning system that analyzes speech audio files and classifies the speaker's emotion (e.g., **happy**, **sad**, **angry**, **neutral**, **fearful**, **disgust**, **surprised**) using audio signal processing and neural networks.

## Project Goals

- Learn and apply core audio signal processing concepts (sampling rate, waveforms, MFCCs, Mel-spectrograms, data augmentation).
- Build and compare a classical ML baseline against Deep Learning models (CNN / CNN+BiLSTM on spectrograms, and optional pretrained speech embeddings such as Wav2Vec2).
- Evaluate fairly using **speaker-independent splits** so the model generalizes to unseen voices.
- Serve the trained model through an interactive web application where users can upload or record audio and view predicted emotions, confidence scores, and audio visualizations.

## Planned Tech Stack

- **Language:** Python 3.12 (`py -3.12` recommended for audio/ML library compatibility)
- **Audio Processing:** `librosa`, `soundfile`, `torchaudio`
- **ML & Deep Learning:** `scikit-learn`, `torch`, `transformers` (optional fine-tuning stage)
- **Visualization:** `matplotlib`, `seaborn`
- **Web App / Demo:** `streamlit` (or FastAPI + frontend)
- **Testing:** `pytest`

## Repository Structure

```text
voice_emotion_recognition/
├── app/                 # Web interface (Streamlit / API) for live demo
├── data/
│   ├── raw/             # Downloaded datasets (RAVDESS, CREMA-D, TESS) - gitignored
│   └── processed/       # Extracted features / metadata manifests - gitignored
├── docs/
│   └── IMPLEMENTATION_PLAN.md
├── models/              # Saved model weights & label encoders - gitignored
├── notebooks/           # Exploratory data analysis & prototyping
├── src/                 # Modular Python source code (preprocessing, features, models, eval)
└── tests/               # Unit tests for audio preprocessing and inference
```

## Setup (Local)

```powershell
# Recommended: use Python 3.12 for full PyTorch & Librosa wheel support
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Roadmap

See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the complete beginner-friendly learning guide, phased implementation plan, commit milestones, and final presentation outcomes.
