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
EMB_DIR = ROOT / "benchmark_72dogs" / "embeddings" / "dog2vec"
OUT_DIR = ROOT / "fingerprint_experiments" / "results"
MODEL_DIR = ROOT / "fingerprint_experiments" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

BATCH_SIZE = 256
EPOCHS = 80
LR = 1e-3
OUT_DIM = 128

print("Loading Dog2Vec embeddings...")

X_train = np.load(EMB_DIR / "train_embeddings.npy").astype("float32")
X_test = np.load(EMB_DIR / "test_embeddings.npy").astype("float32")
y_train_raw = np.load(EMB_DIR / "train_labels.npy", allow_pickle=True)
y_test_raw = np.load(EMB_DIR / "test_labels.npy", allow_pickle=True)
files_test = np.load(EMB_DIR / "test_files.npy", allow_pickle=True)

le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test = le.transform(y_test_raw)

print("Train:", X_train.shape)
print("Test:", X_test.shape)
print("Dogs:", len(le.classes_))

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train).astype("float32")
X_test_s = scaler.transform(X_test).astype("float32")

train_ds = TensorDataset(
    torch.tensor(X_train_s),
    torch.tensor(y_train, dtype=torch.long)
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True
)

class ProjectionMLP(nn.Module):
    def __init__(self, in_dim=768, hidden=512, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        z = self.net(x)
        z = nn.functional.normalize(z, dim=1)
        return z

model = ProjectionMLP(in_dim=X_train_s.shape[1], out_dim=OUT_DIM).to(DEVICE)
loss_fn = SupConLoss(temperature=0.07)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

print("\nTraining supervised contrastive projection...")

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

    if epoch == 1 or epoch % 10 == 0:
        print(f"Epoch {epoch:03d}/{EPOCHS} | loss={np.mean(losses):.4f}")

print("\nExtracting contrastive embeddings...")

@torch.no_grad()
def embed_array(X, batch_size=512):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.tensor(X[i:i+batch_size]).to(DEVICE)
        z = model(xb).cpu().numpy()
        outs.append(z)
    return np.vstack(outs)

Z_train = embed_array(X_train_s)
Z_test = embed_array(X_test_s)

np.save(OUT_DIR / "contrastive_train_embeddings.npy", Z_train)
np.save(OUT_DIR / "contrastive_test_embeddings.npy", Z_test)
torch.save(model.state_dict(), MODEL_DIR / "contrastive_projection_mlp.pt")

print("Contrastive train:", Z_train.shape)
print("Contrastive test:", Z_test.shape)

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

    report = classification_report(true_labels, pred_labels, output_dict=True, 
zero_division=0)
    pd.DataFrame(report).transpose().to_csv(OUT_DIR / f"{name}_report.csv")

    results.append({
        "method": name,
        "accuracy": acc,
        "macro_f1": macro_f1,
    })

# Baseline re-check on original Dog2Vec
eval_classifier(
    "original_dog2vec_logreg",
    LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=-1),
    X_train_s,
    X_test_s,
)

eval_classifier(
    "contrastive_dog2vec_logreg",
    LogisticRegression(max_iter=3000, class_weight="balanced", n_jobs=-1),
    Z_train,
    Z_test,
)

eval_classifier(
    "contrastive_dog2vec_linear_svm",
    LinearSVC(class_weight="balanced", max_iter=10000),
    Z_train,
    Z_test,
)

eval_classifier(
    "contrastive_dog2vec_knn_cosine",
    KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"),
    Z_train,
    Z_test,
)

summary = pd.DataFrame(results)
summary.to_csv(OUT_DIR / "contrastive_fingerprint_summary.csv", index=False)

print("\n=== Summary ===")
print(summary)

print("\nSaved:")
print(OUT_DIR / "contrastive_fingerprint_summary.csv")
print(OUT_DIR / "contrastive_train_embeddings.npy")
print(OUT_DIR / "contrastive_test_embeddings.npy")
print(MODEL_DIR / "contrastive_projection_mlp.pt")
