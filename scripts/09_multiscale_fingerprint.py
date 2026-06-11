import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path.home() / "DogSpeak_Dataset"
BASE = ROOT / "benchmark_72dogs" / "embeddings"
OUT_DIR = ROOT / "fingerprint_experiments" / "results"
MODEL_DIR = ROOT / "fingerprint_experiments" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

BATCH_SIZE = 256
EPOCHS = 200
LR = 8e-4
MARGIN = 0.35
SCALE = 30.0

def load_feat(name):
    D = BASE / name
    return (
        np.load(D / "train_embeddings.npy").astype("float32"),
        np.load(D / "test_embeddings.npy").astype("float32"),
        np.load(D / "train_labels.npy", allow_pickle=True),
        np.load(D / "test_labels.npy", allow_pickle=True),
        np.load(D / "test_files.npy", allow_pickle=True),
    )

Xtr_dog, Xte_dog, y_train_raw, y_test_raw, files_test = load_feat("dog2vec")
Xtr_mfcc, Xte_mfcc, y2_train_raw, y2_test_raw, _ = load_feat("mfcc")

assert np.all(y_train_raw == y2_train_raw)
assert np.all(y_test_raw == y2_test_raw)

sc_dog = StandardScaler()
sc_mfcc = StandardScaler()

Xtr_dog = sc_dog.fit_transform(Xtr_dog).astype("float32")
Xte_dog = sc_dog.transform(Xte_dog).astype("float32")

Xtr_mfcc = sc_mfcc.fit_transform(Xtr_mfcc).astype("float32")
Xte_mfcc = sc_mfcc.transform(Xte_mfcc).astype("float32")

le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test = le.transform(y_test_raw)
num_classes = len(le.classes_)

print("Dog2Vec train:", Xtr_dog.shape)
print("MFCC train:", Xtr_mfcc.shape)
print("Dogs:", num_classes)

train_ds = TensorDataset(
    torch.tensor(Xtr_dog),
    torch.tensor(Xtr_mfcc),
    torch.tensor(y_train, dtype=torch.long),
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
)

class Branch(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)

class MultiScaleFingerprint(nn.Module):
    def __init__(self):
        super().__init__()

        # Split Dog2Vec into 3 learned subspace branches
        self.dog_branch_1 = Branch(768, 512, 64)
        self.dog_branch_2 = Branch(768, 512, 64)
        self.dog_branch_3 = Branch(768, 512, 64)

        # MFCC branch
        self.mfcc_branch = Branch(80, 128, 32)

        # Attention scores for 4 branches
        self.attn = nn.Sequential(
            nn.Linear(64 + 64 + 64 + 32, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 4),
        )

        self.final = nn.Sequential(
            nn.Linear(64 + 64 + 64 + 32, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
        )

    def forward(self, dog, mfcc):
        b1 = self.dog_branch_1(dog)
        b2 = self.dog_branch_2(dog)
        b3 = self.dog_branch_3(dog)
        b4 = self.mfcc_branch(mfcc)

        fused_raw = torch.cat([b1, b2, b3, b4], dim=1)

        weights = torch.softmax(self.attn(fused_raw), dim=1)

        b1 = b1 * weights[:, 0:1]
        b2 = b2 * weights[:, 1:2]
        b3 = b3 * weights[:, 2:3]
        b4 = b4 * weights[:, 3:4]

        fused = torch.cat([b1, b2, b3, b4], dim=1)
        emb = self.final(fused)
        return F.normalize(emb, dim=1)

class ArcFaceHead(nn.Module):
    def __init__(self, emb_dim, num_classes, margin=0.35, scale=30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.margin = margin
        self.scale = scale

    def forward(self, emb, labels):
        W = F.normalize(self.weight, dim=1)
        cosine = F.linear(emb, W).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        theta = torch.acos(cosine)
        target_logits = torch.cos(theta + self.margin)

        one_hot = F.one_hot(labels, num_classes=cosine.size(1)).float()
        logits = cosine * (1 - one_hot) + target_logits * one_hot
        return logits * self.scale

model = MultiScaleFingerprint().to(DEVICE)
head = ArcFaceHead(128, num_classes, margin=MARGIN, scale=SCALE).to(DEVICE)

opt = torch.optim.AdamW(
    list(model.parameters()) + list(head.parameters()),
    lr=LR,
    weight_decay=1e-4,
)

print("\nTraining multiscale fingerprint ArcFace model...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    head.train()
    losses = []

    for dog_x, mfcc_x, yb in train_loader:
        dog_x = dog_x.to(DEVICE)
        mfcc_x = mfcc_x.to(DEVICE)
        yb = yb.to(DEVICE)

        emb = model(dog_x, mfcc_x)
        logits = head(emb, yb)
        loss = F.cross_entropy(logits, yb)

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())

    if epoch == 1 or epoch % 20 == 0:
        print(f"Epoch {epoch:03d}/{EPOCHS} | loss={np.mean(losses):.4f}")

@torch.no_grad()
def embed_arrays(Xdog, Xmfcc, batch_size=512):
    model.eval()
    outs = []
    for i in range(0, len(Xdog), batch_size):
        dog_x = torch.tensor(Xdog[i:i+batch_size]).to(DEVICE)
        mfcc_x = torch.tensor(Xmfcc[i:i+batch_size]).to(DEVICE)
        outs.append(model(dog_x, mfcc_x).cpu().numpy())
    return np.vstack(outs)

print("\nExtracting multiscale fingerprint embeddings...")
Z_train = embed_arrays(Xtr_dog, Xtr_mfcc)
Z_test = embed_arrays(Xte_dog, Xte_mfcc)

np.save(OUT_DIR / "multiscale_train_embeddings.npy", Z_train)
np.save(OUT_DIR / "multiscale_test_embeddings.npy", Z_test)
torch.save(model.state_dict(), MODEL_DIR / "multiscale_fingerprint_model.pt")
torch.save(head.state_dict(), MODEL_DIR / "multiscale_fingerprint_head.pt")

results = []

def eval_classifier(name, clf, Xtr, Xte):
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)

    acc = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")

    true_labels = le.inverse_transform(y_test)
    pred_labels = le.inverse_transform(pred)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    pd.DataFrame({
        "file": files_test,
        "true": true_labels,
        "pred": pred_labels,
        "correct": true_labels == pred_labels,
    }).to_csv(OUT_DIR / f"{name}_predictions.csv", index=False)

    pd.DataFrame(
        classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)
    ).transpose().to_csv(OUT_DIR / f"{name}_report.csv")

    results.append({"method": name, "accuracy": acc, "macro_f1": macro_f1})

eval_classifier(
    "multiscale_logreg",
    LogisticRegression(max_iter=5000, class_weight="balanced", n_jobs=-1),
    Z_train,
    Z_test,
)

eval_classifier(
    "multiscale_linear_svm",
    LinearSVC(class_weight="balanced", max_iter=15000),
    Z_train,
    Z_test,
)

eval_classifier(
    "multiscale_knn_cosine",
    KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"),
    Z_train,
    Z_test,
)

summary = pd.DataFrame(results)
summary.to_csv(OUT_DIR / "multiscale_fingerprint_summary.csv", index=False)

print("\n=== Summary ===")
print(summary)
print("\nSaved:", OUT_DIR / "multiscale_fingerprint_summary.csv")
