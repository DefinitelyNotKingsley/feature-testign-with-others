import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from pytorch_metric_learning.losses import SupConLoss

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path.home() / "DogSpeak_Dataset"
BASE = ROOT / "benchmark_72dogs" / "embeddings"
PITCH = ROOT / "fingerprint_experiments" / "embeddings" / "pitch_spectral"
OUT = ROOT / "fingerprint_experiments" / "results"
MODEL = ROOT / "fingerprint_experiments" / "models"
OUT.mkdir(parents=True, exist_ok=True)
MODEL.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

BATCH_SIZE = 256
EPOCHS = 200
LR = 8e-4
EMB_DIM = 128

def norm_path(f):
    f = str(f)
    while f.startswith("../"):
        f = f[3:]
    if "dogspeak_released/" in f:
        f = f[f.index("dogspeak_released/"):]
    return f

def load_dir(D):
    return (
        np.load(D / "train_embeddings.npy").astype("float32"),
        np.load(D / "test_embeddings.npy").astype("float32"),
        np.load(D / "train_labels.npy", allow_pickle=True),
        np.load(D / "test_labels.npy", allow_pickle=True),
        np.load(D / "train_files.npy", allow_pickle=True),
        np.load(D / "test_files.npy", allow_pickle=True),
    )

def align_features(target_files, target_labels, X_src, files_src, labels_src, name):
    file_to_idx = {norm_path(f): i for i, f in enumerate(files_src)}
    rows = []

    for f in target_files:
        nf = norm_path(f)
        if nf not in file_to_idx:
            raise ValueError(f"{name}: missing file {nf}")
        rows.append(file_to_idx[nf])

    X_aligned = X_src[rows]
    labels_aligned = labels_src[rows]

    if not np.all(labels_aligned == target_labels):
        raise ValueError(f"{name}: label mismatch")

    return X_aligned

Xd_tr, Xd_te, ytr, yte, files_tr, files_te = load_dir(BASE / "dog2vec")
Xm_tr, Xm_te, ytr2, yte2, files_m_tr, files_m_te = load_dir(BASE / "mfcc")
Xp_tr_raw, Xp_te_raw, ytr3, yte3, files_p_tr, files_p_te = load_dir(PITCH)

Xm_tr = align_features(files_tr, ytr, Xm_tr, files_m_tr, ytr2, "mfcc train")
Xm_te = align_features(files_te, yte, Xm_te, files_m_te, yte2, "mfcc test")
Xp_tr = align_features(files_tr, ytr, Xp_tr_raw, files_p_tr, ytr3, "pitch train")
Xp_te = align_features(files_te, yte, Xp_te_raw, files_p_te, yte3, "pitch test")

def scale(Xtr, Xte):
    sc = StandardScaler()
    return sc.fit_transform(Xtr).astype("float32"), sc.transform(Xte).astype("float32")

Xd_tr, Xd_te = scale(Xd_tr, Xd_te)
Xm_tr, Xm_te = scale(Xm_tr, Xm_te)
Xp_tr, Xp_te = scale(Xp_tr, Xp_te)

X_train = np.concatenate([Xd_tr, Xm_tr, Xp_tr], axis=1).astype("float32")
X_test = np.concatenate([Xd_te, Xm_te, Xp_te], axis=1).astype("float32")

le = LabelEncoder()
y_train = le.fit_transform(ytr)
y_test = le.transform(yte)

print("Train:", X_train.shape)
print("Test:", X_test.shape)
print("Dogs:", len(le.classes_))

train_ds = TensorDataset(
    torch.tensor(X_train),
    torch.tensor(y_train, dtype=torch.long),
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
)

class ProjectionMLP(nn.Module):
    def __init__(self, in_dim, emb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(512, emb_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)

model = ProjectionMLP(X_train.shape[1], EMB_DIM).to(DEVICE)
loss_fn = SupConLoss(temperature=0.05)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

print("\nTraining contrastive model on Dog2Vec + MFCC + Pitch/Spectral...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    losses = []

    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        z = model(xb)
        loss = loss_fn(z, yb)

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.item())

    if epoch == 1 or epoch % 20 == 0:
        print(f"Epoch {epoch:03d}/{EPOCHS} | loss={np.mean(losses):.4f}")

@torch.no_grad()
def embed_array(X, batch_size=512):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i+batch_size]).to(DEVICE)
        outs.append(model(xb).cpu().numpy())
    return np.vstack(outs)

print("\nExtracting embeddings...")
Z_train = embed_array(X_train)
Z_test = embed_array(X_test)

np.save(OUT / "contrastive_dog2vec_mfcc_pitch_train_embeddings.npy", Z_train)
np.save(OUT / "contrastive_dog2vec_mfcc_pitch_test_embeddings.npy", Z_test)
torch.save(model.state_dict(), MODEL / "contrastive_dog2vec_mfcc_pitch_mlp.pt")

results = []

def eval_classifier(name, clf):
    clf.fit(Z_train, y_train)
    pred = clf.predict(Z_test)

    acc = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")

    true_labels = le.inverse_transform(y_test)
    pred_labels = le.inverse_transform(pred)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    pd.DataFrame({
        "file": files_te,
        "true": true_labels,
        "pred": pred_labels,
        "correct": true_labels == pred_labels,
    }).to_csv(OUT / f"{name}_predictions.csv", index=False)

    pd.DataFrame(
        classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)
    ).transpose().to_csv(OUT / f"{name}_report.csv")

    results.append({"method": name, "accuracy": acc, "macro_f1": macro_f1})

eval_classifier(
    "contrastive_dog2vec_mfcc_pitch_logreg",
    LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs", n_jobs=-1),
)

eval_classifier(
    "contrastive_dog2vec_mfcc_pitch_linear_svm",
    LinearSVC(class_weight="balanced", max_iter=8000, dual="auto"),
)

eval_classifier(
    "contrastive_dog2vec_mfcc_pitch_knn_cosine",
    KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"),
)

summary = pd.DataFrame(results).sort_values("accuracy", ascending=False)
summary.to_csv(OUT / "contrastive_dog2vec_mfcc_pitch_summary.csv", index=False)

print("\n=== Summary ===")
print(summary)
print("\nSaved:", OUT / "contrastive_dog2vec_mfcc_pitch_summary.csv")
