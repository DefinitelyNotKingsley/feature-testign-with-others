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
EMB_DIM = 128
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

X_train = np.concatenate([Xtr_dog, Xtr_mfcc], axis=1).astype("float32")
X_test = np.concatenate([Xte_dog, Xte_mfcc], axis=1).astype("float32")

le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test = le.transform(y_test_raw)
num_classes = len(le.classes_)

print("Fused train:", X_train.shape)
print("Fused test:", X_test.shape)
print("Dogs:", num_classes)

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

class EmbedNet(nn.Module):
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

class PrototypeHead(nn.Module):
    def __init__(self, num_classes, emb_dim, scale=30.0):
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.prototypes)
        self.scale = scale

    def forward(self, emb):
        proto = F.normalize(self.prototypes, dim=1)
        logits = F.linear(emb, proto) * self.scale
        return logits

model = EmbedNet(X_train.shape[1], EMB_DIM).to(DEVICE)
proto_head = PrototypeHead(num_classes, EMB_DIM, SCALE).to(DEVICE)

opt = torch.optim.AdamW(
    list(model.parameters()) + list(proto_head.parameters()),
    lr=LR,
    weight_decay=1e-4,
)

print("\nTraining prototypical fingerprint model...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    proto_head.train()
    losses = []

    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)

        emb = model(xb)
        logits = proto_head(emb)
        loss = F.cross_entropy(logits, yb)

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

print("\nExtracting prototype embeddings...")
Z_train = embed_array(X_train)
Z_test = embed_array(X_test)

np.save(OUT_DIR / "prototype_train_embeddings.npy", Z_train)
np.save(OUT_DIR / "prototype_test_embeddings.npy", Z_test)
torch.save(model.state_dict(), MODEL_DIR / "prototype_embednet.pt")
torch.save(proto_head.state_dict(), MODEL_DIR / "prototype_head.pt")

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

# Direct nearest learned prototype prediction
with torch.no_grad():
    proto = F.normalize(proto_head.prototypes, dim=1).cpu().numpy()
    sims = Z_test @ proto.T
    pred_proto = sims.argmax(axis=1)

acc = accuracy_score(y_test, pred_proto)
macro_f1 = f1_score(y_test, pred_proto, average="macro")
print("\n=== prototype_direct_cosine ===")
print(f"Accuracy: {acc:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
results.append({"method": "prototype_direct_cosine", "accuracy": acc, "macro_f1": macro_f1})

eval_classifier(
    "prototype_logreg",
    LogisticRegression(max_iter=5000, class_weight="balanced", n_jobs=-1),
    Z_train,
    Z_test,
)

eval_classifier(
    "prototype_linear_svm",
    LinearSVC(class_weight="balanced", max_iter=15000),
    Z_train,
    Z_test,
)

eval_classifier(
    "prototype_knn_cosine",
    KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance"),
    Z_train,
    Z_test,
)

summary = pd.DataFrame(results)
summary.to_csv(OUT_DIR / "prototype_summary.csv", index=False)

print("\n=== Summary ===")
print(summary)
print("\nSaved:", OUT_DIR / "prototype_summary.csv")
