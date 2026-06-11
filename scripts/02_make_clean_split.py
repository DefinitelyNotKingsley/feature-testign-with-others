import pandas as pd
from pathlib import Path

ROOT = Path.home() / "DogSpeak_Dataset"
IN_CSV = ROOT / "fingerprint_experiments" / "dogspeaks_72dogs_100to150_balanced_split.csv"
OUT_CSV = ROOT / "fingerprint_experiments" / "clean_split_existing_files.csv"

df = pd.read_csv(IN_CSV)

exists = df["filepath"].apply(lambda p: (ROOT / p).exists())
clean = df[exists].copy()

removed = df[~exists].copy()

print("Original:", len(df))
print("Existing:", len(clean))
print("Removed missing:", len(removed))

print("\nRemoved dogs:")
print(removed["dog_id"].value_counts())

print("\nRemaining dogs:", clean["dog_id"].nunique())
print("\nRemaining split counts:")
print(clean["split"].value_counts())

clean.to_csv(OUT_CSV, index=False)
print("\nSaved:", OUT_CSV)

