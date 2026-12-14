# Voice Emotion Recognition — Implementation Plan

This plan is designed for a 3rd-year BTech CSE student who is new to audio processing and deep learning. It takes you from foundational concepts to a working, deployed, resume-ready project with clean Git history.

---

## 1. Core Concepts You Need First (Zero-to-One Intuition)

Before writing model code, understand these 5 ideas:

1. **Digital Audio & Sampling Rate:** Sound is a pressure wave. A microphone samples amplitude `sr` times per second (commonly `16,000 Hz` or `22,050 Hz` for speech). A 3-second clip at `16 kHz` is a 1D array of `48,000` numbers.
2. **Spectrogram & Mel-Spectrogram:** A raw waveform shows *loudness over time*, not *pitch/tone*. Applying a **Short-Time Fourier Transform (STFT)** turns a 1D audio clip into a 2D image of frequencies over time. A **Mel-spectrogram** scales frequencies the way human ears perceive pitch—making it ideal as input to a **2D CNN** (just like an image!).
3. **MFCCs (Mel-Frequency Cepstral Coefficients):** A compact numerical summary (e.g., 40 coefficients per frame) capturing vocal tract shape and timbre. Great for fast baselines and recurrent models.
4. **Why Deep Learning Architecture Choices Matter:**
   - **Baseline (Random Forest / SVM on averaged MFCCs):** Fast sanity check, proves your pipeline works.
   - **2D CNN on Mel-Spectrograms:** Learns pitch/energy patterns visually across time and frequency.
   - **CNN + BiLSTM (CRNN) or Attention:** Learns local acoustic features (CNN) + how emotion unfolds across a sentence (BiLSTM).
   - **Pretrained Speech Transformer (Wav2Vec2 / HuBERT, stretch goal):** Uses transfer learning from thousands of hours of speech for top accuracy.
5. **The #1 Mistake to Avoid — Data Leakage:** If the same actor appears in both training and test sets, the model memorizes *the person's voice* instead of *the emotion*. Always use **speaker-independent splits** (GroupKFold / actor-based split).

---

## 2. Recommended Datasets

Start with one, then combine for robustness:

- **RAVDESS** (Ryerson Audio-Visual Database): ~1,440 speech files, 24 actors (12 male, 12 female), 8 emotions. Clean, standardized filenames encoding actor ID and emotion—ideal for starting.
- **CREMA-D**: ~7,442 clips from 91 actors, 6 emotions. Much better diversity and realism.
- **TESS / SAVEE**: Good supplementary datasets once your pipeline supports unified metadata CSVs.

Target 6–7 core classes for strong accuracy and clean confusion matrices: `angry`, `happy`, `sad`, `neutral`, `fearful`, `disgust` (plus `surprised` if using RAVDESS/TESS).

---

## 3. Phased Implementation Plan & Git Commit Milestones

### Phase 1: Data Exploration & Pipeline Setup (Week 1)
- Set up Python 3.12 virtual environment and install dependencies.
- Download **RAVDESS** (speech audio only) into `data/raw/ravdess/`.
- Write a metadata parser (`src/dataset.py`) that scans audio paths and builds a clean `metadata.csv` with `filepath`, `emotion`, `actor_id`, `gender`, and `duration`.
- Create an EDA notebook (`notebooks/01_eda.ipynb`): plot class distribution, clip durations, waveforms, and Mel-spectrograms for *happy* vs. *sad* vs. *angry*.
- **Commit milestone:** `feat: add dataset metadata builder and EDA notebook`

### Phase 2: Audio Preprocessing & Baseline ML Model (Week 2)
- Build `src/preprocess.py`:
  - Resample all clips to `16,000 Hz`, convert to mono.
  - Trim leading/trailing silence (`librosa.effects.trim`).
  - Pad or truncate to fixed duration (e.g., `3.0 seconds`).
- Extract summary features (`MFCC + delta + delta-delta`, zero-crossing rate, spectral centroid, RMS energy).
- Split train/val/test by **actor_id** (e.g., Actors 1–18 train, 19–21 val, 22–24 test).
- Train a **Logistic Regression / SVM / Random Forest** baseline (`src/train_baseline.py`).
- Log Accuracy, Macro-F1, and Confusion Matrix. (Expect ~55–65% on speaker-independent RAVDESS).
- **Commit milestone:** `feat: add audio preprocessing and classical ML baseline`

### Phase 3: Deep Learning Model — CNN / CRNN on Mel-Spectrograms (Weeks 3–4)
- Extract 2D log-Mel-spectrograms (`n_mels=128`) as fixed-size tensors.
- Implement **Audio Data Augmentation** on the training set only (Gaussian noise, time shift, pitch shift, SpecAugment frequency/time masking) to prevent overfitting on small datasets.
- Build a PyTorch **2D CNN** first, then upgrade to **CNN + BiLSTM** (`src/models/crnn.py`).
- Add training loop (`src/train.py`) with early stopping, learning-rate scheduler, best checkpoint saving, and loss/accuracy curves.
- Add multi-dataset support (merge RAVDESS + CREMA-D) to boost generalization.
- **Commit milestone:** `feat: implement PyTorch CRNN model with SpecAugment and training pipeline`

### Phase 4: Error Analysis & Transfer Learning Upgrade (Week 5)
- Evaluate best model on the held-out test speakers (`src/evaluate.py`).
- Inspect the confusion matrix (e.g., why *fearful* and *surprised* or *calm* and *neutral* get confused).
- *(Optional high-impact upgrade)* Fine-tune a pretrained **`facebook/wav2vec2-base`** model with Hugging Face `transformers` and compare Macro-F1 against your CNN/CRNN in a clear benchmark table.
- Write unit tests (`tests/test_preprocess.py`) verifying tensor shapes, deterministic inference, and edge cases (silent or short files).
- **Commit milestone:** `feat: add evaluation suite, model comparison, and unit tests`

### Phase 5: Interactive Demo App & Polish (Week 6)
- Build a **Streamlit** web app (`app/streamlit_app.py`) that lets users:
  - Upload a `.wav`/`.mp3` file OR record directly from a microphone.
  - View the predicted emotion + probability bar chart across all classes.
  - Inspect the audio waveform and Mel-spectrogram visually.
- Update `README.md` with architecture diagram, benchmark results table, screenshots/GIF of the app, and setup steps.
- Deploy for free on **Streamlit Community Cloud** or **Hugging Face Spaces** so recruiters can test it with one click.
- **Commit milestone:** `feat: add Streamlit web app and final documentation`
