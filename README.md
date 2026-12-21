# Voice Emotion Recognition (Speech Emotion Recognition - SER)

[![Open Phase 1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajvi0208/voice-emotion-recognition/blob/main/notebooks/01_eda_colab.ipynb)
[![Open Phase 2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajvi0208/voice-emotion-recognition/blob/main/notebooks/02_baseline_colab.ipynb)

A deep learning system that analyzes speech audio files and classifies the speaker's emotion (e.g., **happy**, **sad**, **angry**, **neutral**, **fearful**, **disgust**, **surprised**) using audio signal processing and neural networks.

## Project Goals

- Learn and apply core audio signal processing concepts (sampling rate, waveforms, MFCCs, Mel-spectrograms, data augmentation).
- Build and compare a classical ML baseline against Deep Learning models (CNN / CNN+BiLSTM on spectrograms, and optional pretrained speech embeddings such as Wav2Vec2).
- Evaluate fairly using **speaker-independent splits** so the model generalizes to unseen voices.
- Serve the trained model through an interactive web application where users can upload or record audio and view predicted emotions, confidence scores, and audio visualizations.

## Cloud Training Workflow (GitHub + Google Colab + Kaggle)

Because deep learning audio models train much faster on a GPU, this project is designed around a **cloud-first workflow**:

1. **GitHub** stores all modular Python code (`src/`), notebooks (`notebooks/`), tests (`tests/`), and documentation.
2. **Kaggle** hosts the datasets (starting with [RAVDESS Emotional Speech Audio](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)), fetched directly inside notebooks via `kagglehub`—no manual zip uploading required.
3. **Google Colab** (free T4 GPU) runs the notebooks directly from GitHub (`File -> Open notebook -> GitHub` or click the **Open in Colab** badge above). You can also run the exact same notebooks on **Kaggle Notebooks**.

## Planned Tech Stack

- **Language:** Python 3.12 (`py -3.12` locally; pre-configured in Google Colab)
- **Audio Processing:** `librosa`, `soundfile`, `torchaudio`
- **ML & Deep Learning:** `scikit-learn`, `torch`, `transformers` (optional fine-tuning stage)
- **Dataset Access:** `kagglehub`
- **Visualization:** `matplotlib`, `seaborn`
- **Web App / Demo:** `streamlit`
- **Testing:** `pytest` / `unittest`

## Repository Structure

```text
voice_emotion_recognition/
├── app/                 # Web interface (Streamlit) for live demo
├── data/
│   ├── raw/             # Downloaded datasets (RAVDESS, CREMA-D) - gitignored
│   └── processed/       # Extracted features / metadata manifests - gitignored
├── docs/
│   └── IMPLEMENTATION_PLAN.md
├── models/              # Saved model weights & label encoders - gitignored
├── notebooks/
│   ├── 01_eda_colab.ipynb      # Phase 1: Kaggle download, metadata, EDA (Colab/Kaggle ready)
│   └── 02_baseline_colab.ipynb # Phase 2: Audio preprocessing & classical ML baseline
├── src/
│   ├── dataset.py              # RAVDESS filename parser, metadata builder, speaker splits
│   ├── preprocess.py           # Resampling, silence trim, MFCC & Mel-spectrogram extraction
│   └── baseline.py             # Logistic Regression, RBF SVM, and Random Forest benchmarks
└── tests/
    ├── test_dataset.py         # Unit tests for metadata parsing & speaker split integrity
    └── test_preprocess.py      # Unit tests for waveform length normalization & scaling
```

## Quick Start

### Option A: Google Colab (Recommended for Training & EDA)
Click the **Open Phase 1 in Colab** badge at the top of this README, switch runtime to **T4 GPU** (`Runtime -> Change runtime type`), and run the cells top-to-bottom.

### Option B: Local Setup (Code Editing & Unit Tests)

```powershell
# Run lightweight unit tests locally
python -m unittest discover -s tests -v

# Optional full local environment (Python 3.12 recommended for ML wheels)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Roadmap

See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the complete beginner-friendly learning guide, phased implementation plan, commit milestones, and final presentation outcomes.
