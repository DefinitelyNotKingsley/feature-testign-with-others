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

def load_dir(D):
    return (
        np.load(D / "train_embeddings.npy").astype("float32"),
        np.load(D / "test_embeddings.npy").astype("float32"),
        np.load(D / "train_labels.npy", allow_pickle=True),
        np.load(D / "test_labels.npy", allow_pickle=True),
        np.load(D / "train_files.npy", allow_pickle=True),
        np.load(D / "test_files.npy", allow_pickle=True),
    )

def norm_path(f):
    f = str(f)
    while f.startswith("../"):
        f = f[3:]
    if "dogspeak_released/" in f:
        f = f[f.index("dogspeak_released/"):]
    return f

def align_features(target_files, target_labels, X_src, files_src, labels_src, name):
    file_to_idx = {norm_path(f): i for i, f in enumerate(files_src)}
    rows = []
    missing = []

    for f in target_files:
        f = norm_path(f)
        if f not in file_to_idx:
            missing.append(f)
        else:
            rows.append(file_to_idx[f])

    if missing:
        raise ValueError(f"{name}: missing {len(missing)} files, first={missing[:5]}")

    X_aligned = X_src[rows]
    labels_aligned = labels_src[rows]

    if not np.all(labels_aligned == target_labels):
        bad = np.where(labels_aligned != target_labels)[0][:10]
        raise ValueError(f"{name}: labels still mismatch at {bad}")

    return X_aligned

Xd_tr, Xd_te, ytr, yte, files_tr, files_te = load_dir(BASE / "dog2vec")
Xm_tr, Xm_te, ytr2, yte2, files_m_tr, files_m_te = load_dir(BASE / "mfcc")
Xp_tr_raw, Xp_te_raw, ytr3, yte3, files_p_tr, files_p_te = load_dir(PITCH)

# Align MFCC and pitch/spectral to Dog2Vec order
Xm_tr = align_features(files_tr, ytr, Xm_tr, files_m_tr, ytr2, "mfcc train")
Xm_te = align_features(files_te, yte, Xm_te, files_m_te, yte2, "mfcc test")

Xp_tr = align_features(files_tr, ytr, Xp_tr_raw, files_p_tr, ytr3, "pitch train")
Xp_te = align_features(files_te, yte, Xp_te_raw, files_p_te, yte3, "pitch test")

def scale(Xtr, Xte):
    sc = StandardScaler()
    return sc.fit_transform(Xtr), sc.transform(Xte)

Xd_tr, Xd_te = scale(Xd_tr, Xd_te)
Xm_tr, Xm_te = scale(Xm_tr, Xm_te)
Xp_tr, Xp_te = scale(Xp_tr, Xp_te)

le = LabelEncoder()
y_train = le.fit_transform(ytr)
y_test = le.transform(yte)

experiments = {
    "pitch_spectral_only": (Xp_tr, Xp_te),
    "dog2vec_pitch_spectral": (
        np.concatenate([Xd_tr, Xp_tr], axis=1),
        np.concatenate([Xd_te, Xp_te], axis=1),
    ),
    "mfcc_pitch_spectral": (
        np.concatenate([Xm_tr, Xp_tr], axis=1),
        np.concatenate([Xm_te, Xp_te], axis=1),
    ),
    "dog2vec_mfcc_pitch_spectral": (
        np.concatenate([Xd_tr, Xm_tr, Xp_tr], axis=1),
        np.concatenate([Xd_te, Xm_te, Xp_te], axis=1),
    ),
}

results = []

for name, (X_train, X_test) in experiments.items():
    print(f"\n=== {name} | shape {X_train.shape} ===")

    for clf_name, clf in [
        ("logreg", LogisticRegression(max_iter=5000, class_weight="balanced", n_jobs=-1)),
        ("linear_svm", LinearSVC(class_weight="balanced", max_iter=15000)),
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
        }).to_csv(OUT / f"{name}_{clf_name}_predictions.csv", index=False)

        pd.DataFrame(
            classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)
        ).transpose().to_csv(OUT / f"{name}_{clf_name}_report.csv")

        results.append({
            "method": name,
            "classifier": clf_name,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "dim": X_train.shape[1],
        })

summary = pd.DataFrame(results).sort_values("accuracy", ascending=False)
summary.to_csv(OUT / "pitch_spectral_fusion_summary.csv", index=False)

print("\n=== Summary ===")
print(summary)
print("\nSaved:", OUT / "pitch_spectral_fusion_summary.csv")
