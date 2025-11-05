# src/features.py
from pathlib import Path
import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm
import soundfile as sf
from .config import (
    DATA_RAW, DATA_PROCESSED, SAMPLE_RATE, N_MFCC, HOP_LENGTH, N_FFT, DURATION_SEC, GENRES
)

def load_mono(path: Path, sr=SAMPLE_RATE, duration=DURATION_SEC):
    y, s = librosa.load(path, sr=sr, mono=True, duration=duration)
    return y, s

# ---------- Base Feature Vector for ML ----------
# ---------- Enhanced Feature Vector for ML ----------
def feature_vector(y, sr=SAMPLE_RATE):
    """Extracts a rich set of spectral, rhythmic, and cepstral features."""

    # --- Core MFCCs and their deltas ---
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # --- Chroma, Spectral & Temporal features ---
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)

    # --- Tempo / Rhythm ---
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tempo = librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0]

    # --- Statistical summaries helper ---
    def stats(mat):
        return np.concatenate([np.mean(mat, axis=1), np.std(mat, axis=1)], axis=0)

    # --- Combine everything ---
    feats = [
        stats(mfcc),
        stats(mfcc_delta),
        stats(mfcc_delta2),
        stats(chroma),
        stats(spec_cent),
        stats(spec_bw),
        stats(spec_contrast),
        stats(rolloff),
        stats(zcr),
        stats(rms),
        np.array([tempo], dtype=np.float32),
    ]

    return np.concatenate(feats, axis=0)


# ---------- NEW: Extended Audio Analysis Features ----------
def analyze_audio(y, sr=SAMPLE_RATE):
    analysis = {}

    # 1️⃣ Tempo / Beat
    try:
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        analysis["tempo"] = round(float(tempo), 2)
        analysis["beats_detected"] = int(len(beat_frames))
    except Exception:
        analysis["tempo"], analysis["beats_detected"] = None, None

    # 2️⃣ Key Detection (using chroma)
    try:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        key_idx = np.argmax(chroma_mean)
        pitch_classes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        analysis["key"] = pitch_classes[key_idx]
    except Exception:
        analysis["key"] = None

    # 3️⃣ Mood / Emotion (simple energy-based heuristic)
    rms = librosa.feature.rms(y=y)[0]
    energy = np.mean(rms)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    if energy > 0.1 and zcr > 0.05:
        mood = "Energetic"
    elif energy > 0.05:
        mood = "Calm"
    else:
        mood = "Sad"
    analysis["mood"] = mood

    # 4️⃣ Vocal vs Instrumental
    try:
        y_harmonic, y_percussive = librosa.effects.hpss(y)
        vocal_ratio = np.mean(np.abs(y_harmonic)) / (np.mean(np.abs(y)) + 1e-6)
        analysis["vocals"] = bool(vocal_ratio > 0.6)
    except Exception:
        analysis["vocals"] = None

    # 5️⃣ Spectral Summary (Timbre)
    try:
        spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        spec_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        analysis["spectral_summary"] = {
            "brightness": round(float(spec_centroid / 5000), 2),
            "richness": round(float(spec_bandwidth / 5000), 2),
            "noisiness": round(float(zcr * 10), 2)
        }
    except Exception:
        analysis["spectral_summary"] = None

    return analysis

# ---------- Dataset Builder ----------
def build_dataset():
    X, y, paths = [], [], []
    for genre in GENRES:
        genre_dir = DATA_RAW / genre
        if not genre_dir.exists():
            print(f"Warning: {genre_dir} not found. Skipping.")
            continue
        for wav in genre_dir.glob("*.wav"):
            try:
                signal, sr = load_mono(wav)
                vec = feature_vector(signal, sr)
                X.append(vec)
                y.append(genre)
                paths.append(str(wav))
            except Exception as e:
                print(f"Error {wav}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=object)
    df = pd.DataFrame(X)
    df["label"] = y
    df["path"] = paths
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out_csv = DATA_PROCESSED / "features.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved features to {out_csv}")
    return X, y

if __name__ == "__main__":
    print("🚀 Building new feature dataset from raw audio...")
    X, y = build_dataset()
    print(f"✅ Feature extraction complete! Shape: {X.shape}, Labels: {len(y)}")

