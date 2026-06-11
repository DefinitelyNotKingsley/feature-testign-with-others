import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

ROOT = Path.home() / "DogSpeak_Dataset"
BASE = ROOT / "benchmark_72dogs" / "embeddings"
PITCH = ROOT / "fingerprint_experiments" / "embeddings" / "pitch_spectral"
OUT = ROOT / "fingerprint_experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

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

def align(target_files, target_labels, X, files, labels, name):
    m = {norm_path(f): i for i, f in enumerate(files)}
    rows = []
    for f in target_files:
        nf = norm_path(f)
        if nf not in m:
            raise ValueError(f"{name} missing {nf}")
        rows.append(m[nf])
    X2 = X[rows]
    y2 = labels[rows]
    if not np.all(y2 == target_labels):
        raise ValueError(f"{name} label mismatch")
    return X2

def scale(Xtr, Xte):
    sc = StandardScaler()
    return sc.fit_transform(Xtr), sc.transform(Xte)

Xd_tr, Xd_te, ytr, yte, files_tr, files_te = load_dir(BASE / "dog2vec")

features = {}
for name, path in [
    ("dog2vec", BASE / "dog2vec"),
    ("mfcc", BASE / "mfcc"),
    ("pitch", PITCH),
    ("ecapa", BASE / "ecapa"),
    ("hubert", BASE / "hubert"),
]:
    Xtr, Xte, ytr2, yte2, ftr, fte = load_dir(path)
    Xtr = align(files_tr, ytr, Xtr, ftr, ytr2, name + " train")
    Xte = align(files_te, yte, Xte, fte, yte2, name + " test")
    Xtr, Xte = scale(Xtr, Xte)
    features[name] = (Xtr, Xte)
    print(name, Xtr.shape, Xte.shape)

le = LabelEncoder()
y_train = le.fit_transform(ytr)
y_test = le.transform(yte)

experiments = {
    "d2v_mfcc_pitch": ["dog2vec", "mfcc", "pitch"],
    "d2v_mfcc_pitch_ecapa": ["dog2vec", "mfcc", "pitch", "ecapa"],
    "d2v_mfcc_pitch_hubert": ["dog2vec", "mfcc", "pitch", "hubert"],
    "d2v_mfcc_pitch_ecapa_hubert": ["dog2vec", "mfcc", "pitch", "ecapa", "hubert"],
    "d2v_mfcc_ecapa": ["dog2vec", "mfcc", "ecapa"],
    "d2v_mfcc_hubert": ["dog2vec", "mfcc", "hubert"],
}

results = []

for exp_name, feat_names in experiments.items():
    X_train = np.concatenate([features[n][0] for n in feat_names], axis=1)
    X_test = np.concatenate([features[n][1] for n in feat_names], axis=1)

    print(f"\n=== {exp_name} | dim={X_train.shape[1]} ===")

    for clf_name, clf in [
        ("logreg", LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs", n_jobs=-1)),
        ("linear_svm", LinearSVC(class_weight="balanced", max_iter=5000, dual="auto")),
    ]:
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)

        acc = accuracy_score(y_test, pred)
        macro_f1 = f1_score(y_test, pred, average="macro")

        print(f"{clf_name}: acc={acc:.4f}, macro_f1={macro_f1:.4f}")

        true_labels = le.inverse_transform(y_test)
        pred_labels = le.inverse_transform(pred)

        pd.DataFrame({
            "file": files_te,
            "true": true_labels,
            "pred": pred_labels,
            "correct": true_labels == pred_labels,
        }).to_csv(OUT / f"{exp_name}_{clf_name}_predictions.csv", index=False)

        pd.DataFrame(
            classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)
        ).transpose().to_csv(OUT / f"{exp_name}_{clf_name}_report.csv")

        results.append({
            "method": exp_name,
            "features": "+".join(feat_names),
            "classifier": clf_name,
            "dim": X_train.shape[1],
            "accuracy": acc,
            "macro_f1": macro_f1,
        })

summary = pd.DataFrame(results).sort_values("accuracy", ascending=False)
summary.to_csv(OUT / "extra_feature_fusion_summary.csv", index=False)

print("\n=== Summary ===")
print(summary)
print("\nSaved:", OUT / "extra_feature_fusion_summary.csv")
