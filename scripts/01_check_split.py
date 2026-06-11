import pandas as pd
from pathlib import Path

ROOT = Path.home() / "DogSpeak_Dataset"
CSV = ROOT / "fingerprint_experiments" / "dogspeaks_72dogs_100to150_balanced_split.csv"

df = pd.read_csv(CSV)

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nSplit counts:")
print(df["split"].value_counts())

print("\nDogs:", df["dog_id"].nunique())
print("\nClips per dog:")
print(df["dog_id"].value_counts().describe())

print("\nBreed counts:")
print(df["breed"].value_counts())

missing = []
for p in df["filepath"]:
    if not (ROOT / p).exists():
        missing.append(p)

print("\nMissing files:", len(missing))
if missing:
    print(missing[:10])
