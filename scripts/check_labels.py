import numpy as np
from pathlib import Path

D = Path.home() / "DogSpeak_Dataset/benchmark_72dogs/embeddings/dog2vec"

y = np.load(D / "train_labels.npy", allow_pickle=True)

print("Dogs:", len(set(y)))
print("Example labels:", sorted(set(y))[:10])
print("Type:", type(y[0]), y[0])
