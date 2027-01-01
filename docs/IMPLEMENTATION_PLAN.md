# Project Roadmap & Design Notes

Working notes and implementation checklist for the Voice Emotion Recognition project.

## Datasets

- **RAVDESS** (`uwrfkaggler/ravdess-emotional-speech-audio`): 1,440 speech clips from 24 actors across 8 emotions (`neutral`, `calm`, `happy`, `sad`, `angry`, `fearful`, `disgust`, `surprised`). Used as the starting dataset because the filenames encode actor ID, emotion, and intensity cleanly.
- **CREMA-D** (planned expansion): 7,442 clips across 91 speakers and 6 emotions (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`). Adding this later should reduce overfitting to RAVDESS's studio recording style.

### Split Strategy
Random train/test splits leak speaker identity (same voice appearing in both splits), which inflates accuracy artificially. All splits in this repo are grouped by `actor_id`:
- Train: Actors 1-18
- Validation: Actors 19-21
- Test: Actors 22-24

## Audio Pipeline Notes

- Resample all inputs to `16,000 Hz` mono.
- Trim leading and trailing silence (`top_db=25`), then center-pad or center-crop to `3.0s` (`48,000` samples) and peak-normalize.
- Classical features (250-dim): mean and std of 40 MFCCs, delta, delta-delta, zero-crossing rate, spectral centroid, bandwidth, rolloff, and RMS energy.
- Deep learning features: standardized 2D log-Mel-spectrogram (`n_mels=128`, `n_fft=1024`, `hop_length=512`, `fmax=8000`).

## Milestones

### Phase 1: Dataset Parsing & EDA
- [x] Parse RAVDESS filenames into structured metadata (`src/dataset.py`)
- [x] Deduplicate nested folders in the Kaggle archive and enforce speaker-independent splits
- [x] Plot emotion distribution, clip lengths, waveforms, and log-Mel-spectrograms (`notebooks/01_eda_colab.ipynb`)

### Phase 2: Preprocessing & Classical Baseline
- [x] Implement consistent audio normalization, trimming, and feature extraction (`src/preprocess.py`)
- [x] Benchmark Logistic Regression, RBF SVM, and Random Forest (`src/baseline.py`)
- [x] Plot confusion matrix and per-class F1 on held-out test speakers (`notebooks/02_baseline_colab.ipynb`)

### Phase 3: Deep Learning (CNN / CRNN)
- [x] Build PyTorch Dataset with training-only augmentations (noise, time shift, gain, SpecAugment) (`src/augment.py`, `src/train.py`)
- [x] Implement CNN + BiLSTM + temporal attention classifier on log-Mel-spectrograms (`src/models/crnn.py`)
- [x] Add Colab training notebook with early stopping, LR scheduling, and checkpointing (`notebooks/03_crnn_colab.ipynb`)
- [ ] Run Phase 3 on Colab T4 GPU and compare test Macro-F1 against the Phase 2 baseline

### Phase 4: Error Analysis, Tests & Transfer Learning
- [x] Implement error analysis helpers (confused pairs, intensity/actor breakdown, benchmark loader) (`src/evaluate.py`)
- [x] Add Wav2Vec2-base fine-tuning pipeline and Colab evaluation notebook (`src/transfer.py`, `notebooks/04_eval_wav2vec2_colab.ipynb`)
- [x] Add checkpoint inference helper for downstream app integration (`src/infer.py`)
- [x] Add unit tests for error analysis and preprocessing edge cases (`tests/test_evaluate.py`, `tests/test_preprocess.py`)
- [ ] Run Phase 4 on Colab T4 GPU and record final benchmark numbers

### Phase 5: Demo App
- [ ] Build a Streamlit app (`app/streamlit_app.py`) for uploading or recording `.wav` files
- [ ] Show predicted emotion, class probabilities, waveform, and Mel-spectrogram
- [ ] Document final benchmark numbers in `README.md`
