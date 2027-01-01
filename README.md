# Voice Emotion Recognition

[![Open Phase 1 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajvi0208/voice-emotion-recognition/blob/main/notebooks/01_eda_colab.ipynb)
[![Open Phase 2 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajvi0208/voice-emotion-recognition/blob/main/notebooks/02_baseline_colab.ipynb)
[![Open Phase 3 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajvi0208/voice-emotion-recognition/blob/main/notebooks/03_crnn_colab.ipynb)
[![Open Phase 4 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajvi0208/voice-emotion-recognition/blob/main/notebooks/04_eval_wav2vec2_colab.ipynb)

Speech emotion classification from audio recordings using acoustic feature extraction and deep learning in PyTorch.

## Overview

The goal is to classify short speech clips into emotion categories (`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`) starting from raw `.wav` files.

Main design choices so far:
- **Speaker-independent splits:** Train, validation, and test splits are separated strictly by `actor_id` (Actors 1-18 train, 19-21 val, 22-24 test on RAVDESS) so the model does not overfit to speaker identity.
- **Baseline first:** Before jumping to neural networks, I built a classical ML baseline using summary MFCC and spectral statistics to get a reference Macro-F1 score.
- **Colab + Kaggle setup:** Datasets are pulled inside Colab/Kaggle notebooks via `kagglehub` instead of keeping large audio files in git or training on CPU locally.

## Tech Stack

- Python 3.12
- `librosa`, `soundfile`, `torchaudio` for audio processing
- `scikit-learn` for baseline models
- `torch` and `transformers` for deep learning and transfer learning models
- `kagglehub` for dataset downloads
- `streamlit` for the inference app (planned)

## Project Layout

```text
voice_emotion_recognition/
├── app/                 # Web UI (planned)
├── data/
│   ├── raw/             # Downloaded audio datasets (ignored in git)
│   └── processed/       # Generated metadata CSVs (ignored in git)
├── docs/
│   └── IMPLEMENTATION_PLAN.md
├── models/              # Saved weights and metrics (ignored in git)
├── notebooks/
│   ├── 01_eda_colab.ipynb
│   ├── 02_baseline_colab.ipynb
│   ├── 03_crnn_colab.ipynb
│   └── 04_eval_wav2vec2_colab.ipynb
├── src/
│   ├── dataset.py       # RAVDESS filename parser and actor-based splits
│   ├── preprocess.py    # Resampling, trimming, MFCC and Mel-spectrogram extraction
│   ├── augment.py       # Waveform noise/shift/gain and SpecAugment masks
│   ├── baseline.py      # Logistic Regression, SVM (RBF), and Random Forest
│   ├── train.py         # PyTorch Dataset, training loop, early stopping, checkpointing
│   ├── transfer.py      # Wav2Vec2-base fine-tuning pipeline
│   ├── evaluate.py      # Confusion-pair analysis, group breakdowns, benchmark loader
│   ├── infer.py         # Saved checkpoint loading and single-file prediction
│   └── models/
│       └── crnn.py      # 2D CNN + BiLSTM + temporal attention classifier
└── tests/
    ├── test_dataset.py
    ├── test_preprocess.py
    ├── test_augment.py
    └── test_evaluate.py
```

## Running the Project

### Google Colab / Kaggle
Open either notebook using the Colab badges above. If running Phase 2 or later, switch the runtime to a GPU (`Runtime -> Change runtime type -> T4 GPU`).

If Kaggle prompts for credentials when calling `kagglehub`, add `KAGGLE_USERNAME` and `KAGGLE_KEY` under Colab Secrets.

### Local (code edits and unit tests)

```powershell
python -m unittest discover -s tests -v
```

If you want to run the audio scripts locally too:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Progress Notes

See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the milestone checklist and architecture notes.
