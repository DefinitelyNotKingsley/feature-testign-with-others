import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = Path.home() / "DogSpeak_Dataset"
BASE = ROOT / "benchmark_72dogs" / "embeddings"
OUT_DIR = ROOT / "fingerprint_experiments" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_CLUSTERS = 8
MIN_CLUSTER_SAMPLES = 100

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

Xtr_dog = sc_dog.fit_transform(Xtr_dog)
Xte_dog = sc_dog.transform(Xte_dog)

Xtr_mfcc = sc_mfcc.fit_transform(Xtr_mfcc)
Xte_mfcc = sc_mfcc.transform(Xte_mfcc)

X_train = np.concatenate([Xtr_dog, Xtr_mfcc], axis=1)
X_test = np.concatenate([Xte_dog, Xte_mfcc], axis=1)

le = LabelEncoder()
y_train = le.fit_transform(y_train_raw)
y_test = le.transform(y_test_raw)

print("Train:", X_train.shape)
print("Test:", X_test.shape)
print("Dogs:", len(le.classes_))

print("\nClustering bark types...")
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20)
train_clusters = kmeans.fit_predict(X_train)
test_clusters = kmeans.predict(X_test)

print("Train cluster counts:")
print(pd.Series(train_clusters).value_counts().sort_index())

print("\nTraining global fallback classifier...")
global_clf = LogisticRegression(
    max_iter=5000,
    class_weight="balanced",
    n_jobs=-1,
)
global_clf.fit(X_train, y_train)

experts = {}

print("\nTraining cluster experts...")
for c in range(N_CLUSTERS):
    idx = train_clusters == c
    n = idx.sum()
    unique_dogs = len(np.unique(y_train[idx]))

    print(f"Cluster {c}: samples={n}, dogs={unique_dogs}")

    if n >= MIN_CLUSTER_SAMPLES and unique_dogs > 2:
        clf = LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            n_jobs=-1,
        )
        clf.fit(X_train[idx], y_train[idx])
        experts[c] = clf

print("\nScoring test set...")
preds = []

for x, c in zip(X_test, test_clusters):
    x = x.reshape(1, -1)

    if c in experts:
        pred = experts[c].predict(x)[0]
    else:
        pred = global_clf.predict(x)[0]

    preds.append(pred)

preds = np.array(preds)

acc = accuracy_score(y_test, preds)
macro_f1 = f1_score(y_test, preds, average="macro")

true_labels = le.inverse_transform(y_test)
pred_labels = le.inverse_transform(preds)

print("\n=== Bark-Type Experts Results ===")
print(f"Accuracy: {acc:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

pd.DataFrame({
    "file": files_test,
    "true": true_labels,
    "pred": pred_labels,
    "correct": true_labels == pred_labels,
    "cluster": test_clusters,
}).to_csv(OUT_DIR / "bark_type_experts_predictions.csv", index=False)

pd.DataFrame(
    classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)
).transpose().to_csv(OUT_DIR / "bark_type_experts_report.csv")

summary = pd.DataFrame([{
    "method": "bark_type_experts_logreg",
    "n_clusters": N_CLUSTERS,
    "accuracy": acc,
    "macro_f1": macro_f1,
}])
summary.to_csv(OUT_DIR / "bark_type_experts_summary.csv", index=False)

print("\nSaved:", OUT_DIR / "bark_type_experts_summary.csv")
