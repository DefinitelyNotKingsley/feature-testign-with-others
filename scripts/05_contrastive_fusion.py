import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pytorch_metric_learning.losses import SupConLoss

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report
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
OUT_DIM = 128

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

# Scale each feature family separately, then fuse
sc_dog = StandardScaler()
sc_mfcc = StandardScaler()

Xtr_dog = sc_dog.fit_transform(Xtr_dog).astype("float32")
Xte_dog = sc_dog.transform(Xte_dog).astype("float32")

Xtr_mfcc = sc_mfcc.fit_transform(Xtr_mfcc).astype("float32")
Xte_mfcc = sc_mfcc.transform(Xte_mfcc).astype("float32")

X_train = np.concatenate([Xtr_dog, Xtr_mfcc], axis=1).astype("float32")
X_test = np.concatenate([Xte_dog, Xte_mfcc], axis=1).astype("float32")

le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test = le.transform(y_test_raw)

print("Fused train:", X_train.shape)
print("Fused test:", X_test.shape)
print("Dogs:", len(le.classes_))

train_ds = TensorDataset(
    torch.tensor(X_train),
    torch.tensor(y_train, dtype=torch.long)
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

class ProjectionMLP(nn.Module):
    def __init__(self, in_dim, out_dim=128):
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

            nn.Linear(512, out_dim),
        )

    def forward(self, x):
        z = self.net(x)
        return nn.functional.normalize(z, dim=1)

model = ProjectionMLP(X_train.shape[1], OUT_DIM).to(DEVICE)
loss_fn = SupConLoss(temperature=0.05)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

print("\nTraining contrastive fusion model...")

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

print("\nExtracting fusion contrastive embeddings...")
Z_train = embed_array(X_train)
Z_test = embed_array(X_test)

np.save(OUT_DIR / "contrastive_fusion_train_embeddings.npy", Z_train)
np.save(OUT_DIR / "contrastive_fusion_test_embeddings.npy", Z_test)
torch.save(model.state_dict(), MODEL_DIR / "contrastive_fusion_projection_mlp.pt")

results = []

def eval_classifier(name, clf, Xtr, Xte):
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)

    acc = accuracy_score(y_test, pred)
    macro_f1 = f1_score(y_test, pred, average="macro")

    pred_labels = le.inverse_transform(pred)
    true_labels = le.inverse_transform(y_test)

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

# Original fused baseline
eval_classifier(
    "original_dog2vec_mfcc_logreg",
    LogisticRegression(max_iter=5000, class_weight="balanced", n_jobs=-1),
    X_train,
    X_test,
)

eval_classifier(
    "original_dog2vec_mfcc_linear_svm",
    LinearSVC(class_weight="balanced", max_iter=15000),
    X_train,
    X_test,
)

# Contrastive fused embeddings
eval_classifier(
    "contrastive_fusion_logreg",
    LogisticRegression(max_iter=5000, class_weight="balanced", n_jobs=-1),
    Z_train,
    Z_test,
)

eval_classifier(
    "contrastive_fusion_linear_svm",
    LinearSVC(class_weight="balanced", max_iter=15000),
    Z_train,
    Z_test,
)

eval_classifier(
    "contrastive_fusion_knn_cosine",
    KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"),
    Z_train,
    Z_test,
)

summary = pd.DataFrame(results)
summary.to_csv(OUT_DIR / "contrastive_fusion_summary.csv", index=False)

print("\n=== Summary ===")
print(summary)
print("\nSaved:", OUT_DIR / "contrastive_fusion_summary.csv")
