import random
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

ROOT = Path.home() / "DogSpeak_Dataset"
SPLIT = ROOT / "fingerprint_experiments" / "clean_split_existing_files.csv"
OUT = ROOT / "fingerprint_experiments" / "results"
MODEL_DIR = ROOT / "fingerprint_experiments" / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

SR = 16000
MAX_SEC = 2.0
N_SAMPLES = int(SR * MAX_SEC)

N_MELS = 96
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3
EMB_DIM = 128
MARGIN = 0.35
SCALE = 30.0
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

df = pd.read_csv(SPLIT)
df["abs_path"] = df["filepath"].apply(lambda p: str(ROOT / p))

train_df = df[df["split"] == "train"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

le = LabelEncoder()
train_y = le.fit_transform(train_df["dog_id"])
test_y = le.transform(test_df["dog_id"])
num_classes = len(le.classes_)

print("Train clips:", len(train_df))
print("Test clips:", len(test_df))
print("Dogs:", num_classes)

mel_tf = torchaudio.transforms.MelSpectrogram(
    sample_rate=SR,
    n_fft=1024,
    hop_length=256,
    n_mels=N_MELS,
    f_min=50,
    f_max=8000,
)

amp_to_db = torchaudio.transforms.AmplitudeToDB()

class BarkDataset(Dataset):
    def __init__(self, df, labels, augment=False):
        self.df = df
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def load_audio(self, path):
        wav, sr = torchaudio.load(path)
        wav = wav.mean(dim=0)

        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)

        if len(wav) > N_SAMPLES:
            if self.augment:
                start = random.randint(0, len(wav) - N_SAMPLES)
            else:
                start = (len(wav) - N_SAMPLES) // 2
            wav = wav[start:start + N_SAMPLES]
        else:
            pad = N_SAMPLES - len(wav)
            wav = F.pad(wav, (0, pad))

        if self.augment:
            # small noise
            if random.random() < 0.5:
                wav = wav + 0.005 * torch.randn_like(wav)

            # random gain
            if random.random() < 0.5:
                gain = random.uniform(0.8, 1.2)
                wav = wav * gain

        return wav.clamp(-1, 1)

    def __getitem__(self, idx):
        path = self.df.loc[idx, "abs_path"]
        y = int(self.labels[idx])

        wav = self.load_audio(path)
        mel = mel_tf(wav)
        mel = amp_to_db(mel)

        # normalize per clip
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)

        return mel.unsqueeze(0), y

train_ds = BarkDataset(train_df, train_y, augment=True)
test_ds = BarkDataset(test_df, test_y, augment=False)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

class SmallCNN(nn.Module):
    def __init__(self, emb_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, emb_dim),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return F.normalize(x, dim=1)

class ArcFaceHead(nn.Module):
    def __init__(self, emb_dim, num_classes, margin=0.35, scale=30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.margin = margin
        self.scale = scale

    def forward(self, emb, labels):
        W = F.normalize(self.weight, dim=1)
        cosine = F.linear(emb, W).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cosine)
        target = torch.cos(theta + self.margin)
        one_hot = F.one_hot(labels, num_classes=cosine.size(1)).float()
        logits = cosine * (1 - one_hot) + target * one_hot
        return logits * self.scale

model = SmallCNN(EMB_DIM).to(DEVICE)
head = ArcFaceHead(EMB_DIM, num_classes, MARGIN, SCALE).to(DEVICE)

opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=LR, weight_decay=1e-4)

print("\nTraining raw-audio CNN ArcFace...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    head.train()
    losses = []

    for xb, yb in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        emb = model(xb)
        logits = head(emb, yb)
        loss = F.cross_entropy(logits, yb)

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())

    print(f"Epoch {epoch:03d}/{EPOCHS} | loss={np.mean(losses):.4f}")

@torch.no_grad()
def extract(loader):
    model.eval()
    Z = []
    Y = []
    for xb, yb in tqdm(loader, desc="extract"):
        xb = xb.to(DEVICE)
        emb = model(xb).cpu().numpy()
        Z.append(emb)
        Y.append(yb.numpy())
    return np.vstack(Z), np.concatenate(Y)

print("\nExtracting raw CNN embeddings...")
Z_train, y_train2 = extract(DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0))
Z_test, y_test2 = extract(test_loader)

np.save(OUT / "raw_cnn_arcface_train_embeddings.npy", Z_train)
np.save(OUT / "raw_cnn_arcface_test_embeddings.npy", Z_test)
torch.save(model.state_dict(), MODEL_DIR / "raw_cnn_arcface_model.pt")
torch.save(head.state_dict(), MODEL_DIR / "raw_cnn_arcface_head.pt")

results = []

def eval_clf(name, clf):
    clf.fit(Z_train, train_y)
    pred = clf.predict(Z_test)

    acc = accuracy_score(test_y, pred)
    macro_f1 = f1_score(test_y, pred, average="macro")

    true_labels = le.inverse_transform(test_y)
    pred_labels = le.inverse_transform(pred)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    pd.DataFrame({
        "file": test_df["filepath"].values,
        "true": true_labels,
        "pred": pred_labels,
        "correct": true_labels == pred_labels,
    }).to_csv(OUT / f"{name}_predictions.csv", index=False)

    pd.DataFrame(
        classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)
    ).transpose().to_csv(OUT / f"{name}_report.csv")

    results.append({"method": name, "accuracy": acc, "macro_f1": macro_f1})

eval_clf("raw_cnn_arcface_logreg", LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=-1))
eval_clf("raw_cnn_arcface_linear_svm", LinearSVC(class_weight="balanced", max_iter=8000, dual="auto"))
eval_clf("raw_cnn_arcface_knn_cosine", KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"))

summary = pd.DataFrame(results).sort_values("accuracy", ascending=False)
summary.to_csv(OUT / "raw_cnn_arcface_summary.csv", index=False)

print("\n=== Summary ===")
print(summary)
print("\nSaved:", OUT / "raw_cnn_arcface_summary.csv")
