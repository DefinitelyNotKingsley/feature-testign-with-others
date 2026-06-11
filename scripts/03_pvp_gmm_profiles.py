import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

ROOT = Path.home() / "DogSpeak_Dataset"
EMB_DIR = ROOT / "benchmark_72dogs" / "embeddings" / "dog2vec"
OUT_DIR = ROOT / "fingerprint_experiments" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Settings to try
N_CLUSTERS = 8          # bark-type clusters
GMM_COMPONENTS = 2      # per-dog/per-cluster mixture components
MIN_SAMPLES = 5         # minimum samples needed for dog+cluster GMM

print("Loading embeddings...")

X_train = np.load(EMB_DIR / "train_embeddings.npy")
y_train = np.load(EMB_DIR / "train_labels.npy", allow_pickle=True)
files_train = np.load(EMB_DIR / "train_files.npy", allow_pickle=True)

X_test = np.load(EMB_DIR / "test_embeddings.npy")
y_test = np.load(EMB_DIR / "test_labels.npy", allow_pickle=True)
files_test = np.load(EMB_DIR / "test_files.npy", allow_pickle=True)

dogs = sorted(np.unique(y_train))

print("Train:", X_train.shape)
print("Test:", X_test.shape)
print("Dogs:", len(dogs))

# Normalize features
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("\nClustering bark types...")
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20)
train_clusters = kmeans.fit_predict(X_train_s)
test_clusters = kmeans.predict(X_test_s)

print("Cluster counts:")
print(pd.Series(train_clusters).value_counts().sort_index())

# Build global fallback dog GMMs
print("\nTraining global dog GMM profiles...")
global_gmms = {}

for dog in tqdm(dogs):
    Xd = X_train_s[y_train == dog]
    n_comp = min(GMM_COMPONENTS, len(Xd))
    gmm = GaussianMixture(
        n_components=n_comp,
        covariance_type="diag",
        reg_covar=1e-4,
        random_state=42,
        max_iter=200,
    )
    gmm.fit(Xd)
    global_gmms[dog] = gmm

# Build dog-specific GMM per bark cluster
print("\nTraining PVP-style dog+cluster GMM profiles...")
cluster_gmms = {}

for dog in tqdm(dogs):
    cluster_gmms[dog] = {}
    dog_mask = y_train == dog

    for c in range(N_CLUSTERS):
        mask = dog_mask & (train_clusters == c)
        Xdc = X_train_s[mask]

        if len(Xdc) >= MIN_SAMPLES:
            n_comp = min(GMM_COMPONENTS, len(Xdc))
            gmm = GaussianMixture(
                n_components=n_comp,
                covariance_type="diag",
                reg_covar=1e-4,
                random_state=42,
                max_iter=200,
            )
            gmm.fit(Xdc)
            cluster_gmms[dog][c] = gmm

print("\nScoring test clips...")
preds = []
top3_preds = []

for x, c in tqdm(zip(X_test_s, test_clusters), total=len(X_test_s)):
    x2 = x.reshape(1, -1)
    scores = {}

    for dog in dogs:
        # Use cluster-specific profile if available, otherwise fallback to global dog profile
        if c in cluster_gmms[dog]:
            scores[dog] = cluster_gmms[dog][c].score(x2)
        else:
            scores[dog] = global_gmms[dog].score(x2)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    preds.append(ranked[0][0])
    top3_preds.append([d for d, s in ranked[:3]])

preds = np.array(preds)

acc = accuracy_score(y_test, preds)
macro_f1 = f1_score(y_test, preds, average="macro")
top3_acc = np.mean([true in top3 for true, top3 in zip(y_test, top3_preds)])

print("\n=== Dog2Vec + PVP-style GMM Results ===")
print(f"Accuracy: {acc:.4f}")
print(f"Macro F1: {macro_f1:.4f}")
print(f"Top-3 Accuracy: {top3_acc:.4f}")

report = classification_report(y_test, preds, output_dict=True, zero_division=0)
pd.DataFrame(report).transpose().to_csv(OUT_DIR / "pvp_gmm_classification_report.csv")

pred_df = pd.DataFrame({
    "file": files_test,
    "true": y_test,
    "pred": preds,
    "correct": y_test == preds,
    "cluster": test_clusters,
})
pred_df.to_csv(OUT_DIR / "pvp_gmm_predictions.csv", index=False)

summary = pd.DataFrame([{
    "method": "dog2vec_pvp_gmm",
    "n_clusters": N_CLUSTERS,
    "gmm_components": GMM_COMPONENTS,
    "min_samples": MIN_SAMPLES,
    "accuracy": acc,
    "macro_f1": macro_f1,
    "top3_accuracy": top3_acc,
}])
summary.to_csv(OUT_DIR / "pvp_gmm_summary.csv", index=False)

print("\nSaved:")
print(OUT_DIR / "pvp_gmm_predictions.csv")
print(OUT_DIR / "pvp_gmm_classification_report.csv")
print(OUT_DIR / "pvp_gmm_summary.csv")
