import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from tqdm import tqdm

ROOT = Path.home() / "DogSpeak_Dataset"
SPLIT = ROOT / "fingerprint_experiments" / "clean_split_existing_files.csv"
OUT = ROOT / "fingerprint_experiments" / "embeddings" / "pitch_spectral"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(SPLIT)

def extract_features(path):
    y, sr = librosa.load(path, sr=16000, mono=True)

    feats = []

    # Pitch / F0
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    f0_clean = f0[~np.isnan(f0)]
    if len(f0_clean) == 0:
        f0_clean = np.array([0.0])

    for arr in [f0_clean, voiced_prob]:
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            arr = np.array([0.0])
        feats += [
            np.mean(arr), np.std(arr), np.min(arr), np.max(arr),
            np.percentile(arr, 25), np.percentile(arr, 50), np.percentile(arr, 75)
        ]

    # Spectral features
    feature_list = [
        librosa.feature.spectral_centroid(y=y, sr=sr)[0],
        librosa.feature.spectral_bandwidth(y=y, sr=sr)[0],
        librosa.feature.spectral_rolloff(y=y, sr=sr)[0],
        librosa.feature.spectral_flatness(y=y)[0],
        librosa.feature.zero_crossing_rate(y)[0],
        librosa.feature.rms(y=y)[0],
    ]

    for arr in feature_list:
        feats += [
            np.mean(arr), np.std(arr), np.min(arr), np.max(arr),
            np.percentile(arr, 25), np.percentile(arr, 50), np.percentile(arr, 75)
        ]

    return np.array(feats, dtype=np.float32)

for split in ["train", "test"]:
    sub = df[df["split"] == split].reset_index(drop=True)

    X = []
    labels = []
    files = []
    breeds = []

    for _, row in tqdm(sub.iterrows(), total=len(sub), desc=split):
        wav_path = ROOT / row["filepath"]
        try:
            feat = extract_features(wav_path)
            X.append(feat)
            labels.append(row["dog_id"])
            files.append(row["filepath"])
            breeds.append(row["breed"])
        except Exception as e:
            print("FAILED:", wav_path, e)

    np.save(OUT / f"{split}_embeddings.npy", np.vstack(X))
    np.save(OUT / f"{split}_labels.npy", np.array(labels))
    np.save(OUT / f"{split}_files.npy", np.array(files))
    np.save(OUT / f"{split}_breeds.npy", np.array(breeds))

    print(split, np.vstack(X).shape)

print("Saved:", OUT)
