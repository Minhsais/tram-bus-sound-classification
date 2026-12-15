"""
COMP.SGN.120 Introduction to Audio Processing - Project work
Binary sound classification: tram vs. bus
Minh Sai and Huy Hoang Le

Usage
-----
Train and evaluate on the whole dataset (folder with bus/ and tram/ sub-folders):
    python project_sai_le.py --data tram_bus

Classify one signal with the model saved by the training run:
    python project_sai_le.py --predict tram_bus/tram/tram_01.wav

Evaluate the saved model on a separate test folder (one sub-folder per class):
    python project_sai_le.py --test test

Recreate the four report figures and the extra statistics used in the report:
    python project_sai_le.py --report --data tram_bus --test test
"""

import argparse
import glob
import os

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, precision_score, recall_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CLASSES = ["bus", "tram"]          # label 0 = bus, label 1 = tram (positive class)
SR = 22050                         # all files are resampled to this rate
N_FFT = 2048                       # ~93 ms frames
HOP = 512                          # ~23 ms hop
N_MFCC = 20
SEED = 42
MODEL_FILE = "model_tram_bus.joblib"
FIG_DIR = "figures"
REPORT_DIR = "report_figs"



# 1. Loading and normalisation

def load_audio(path):
    """Read a wav file, convert to mono, resample to SR and peak-normalise."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    y = y - np.mean(y)                      # remove DC offset
    y = y / (np.max(np.abs(y)) + 1e-12)     # peak normalisation to [-1, 1]
    return y


def list_files(data_dir):
    files, labels = [], []
    for label, cls in enumerate(CLASSES):
        found = sorted(glob.glob(os.path.join(data_dir, cls, "*.wav")))
        files += found
        labels += [label] * len(found)
    return files, np.array(labels)



# 2. Feature extraction

FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(N_MFCC)]
    + [f"mfcc{i}_std" for i in range(N_MFCC)]
    + [f"dmfcc{i}_mean" for i in range(N_MFCC)]
    + ["centroid_mean", "centroid_std", "bandwidth_mean", "rolloff_mean",
       "flatness_mean", "zcr_mean", "rms_mean", "rms_std", "low_energy_ratio"]
)


def extract_features(y):
    """One fixed-length feature vector per recording (statistics over frames)."""
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hann")) ** 2
    mel = librosa.feature.melspectrogram(S=S, sr=SR, n_mels=40)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    dmfcc = librosa.feature.delta(mfcc)

    centroid = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=SR)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=SR, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=S)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0]
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]

    # share of the energy below 250 Hz (engine rumble vs. electric motor / rails)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)
    low_ratio = S[freqs < 250].sum() / (S.sum() + 1e-12)

    return np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1), dmfcc.mean(axis=1),
        [centroid.mean(), centroid.std(), bandwidth.mean(), rolloff.mean(),
         flatness.mean(), zcr.mean(), rms.mean(), rms.std(), low_ratio],
    ])


# 3. Models

def candidate_models():
    """Simple binary classifiers, each with feature standardisation."""
    models = {}
    for C in [0.1, 1, 10, 100]:
        models[f"SVM (RBF, C={C})"] = make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale"))
    for k in [1, 3, 5, 7]:
        models[f"kNN (k={k})"] = make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    for C in [0.01, 0.1, 1, 10]:
        models[f"LogReg (C={C})"] = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    return models


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }


# Plots
def plot_dataset(files, labels, signals):
    durations = [len(s) / SR for s in signals]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    counts = [np.sum(labels == i) for i in range(len(CLASSES))]
    ax[0].bar(CLASSES, counts, color=["tab:blue", "tab:orange"])
    ax[0].set_title("Number of recordings per class"); ax[0].set_ylabel("Files")
    ax[0].set_xlabel("Class")
    for i, c in enumerate(counts):
        ax[0].text(i, c + 0.3, str(c), ha="center")
    for i, cls in enumerate(CLASSES):
        ax[1].hist([d for d, l in zip(durations, labels) if l == i],
                   bins=8, alpha=0.7, label=cls)
    ax[1].set_title("Duration of recordings"); ax[1].set_xlabel("Duration (s)")
    ax[1].set_ylabel("Files")
    ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/1_dataset.png", dpi=150); plt.close()


def plot_spectrograms(files, labels, signals):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for i, cls in enumerate(CLASSES):
        idx = int(np.where(labels == i)[0][0])
        D = librosa.amplitude_to_db(np.abs(librosa.stft(signals[idx], n_fft=N_FFT,
                                                        hop_length=HOP)), ref=np.max)
        img = librosa.display.specshow(D, sr=SR, hop_length=HOP, x_axis="time",
                                       y_axis="log", ax=ax[i], cmap="magma")
        ax[i].set_title(f"{cls}: {os.path.basename(files[idx])}")
        ax[i].set_xlabel("Time (s)"); ax[i].set_ylabel("Frequency (Hz)")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    plt.savefig(f"{FIG_DIR}/2_spectrograms.png", dpi=150, bbox_inches="tight"); plt.close()


def plot_features(X, labels):
    picks = ["centroid_mean", "rolloff_mean", "low_energy_ratio", "mfcc1_mean"]
    fig, ax = plt.subplots(1, len(picks), figsize=(13, 3.5))
    for a, name in zip(ax, picks):
        col = X[:, FEATURE_NAMES.index(name)]
        a.boxplot([col[labels == i] for i in range(len(CLASSES))])
        a.set_xticks(range(1, len(CLASSES) + 1), CLASSES)
        a.set_title(name); a.set_xlabel("Class"); a.set_ylabel("Feature value")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/3_features.png", dpi=150); plt.close()

    Z = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
    plt.figure(figsize=(5, 4))
    for i, cls in enumerate(CLASSES):
        plt.scatter(Z[labels == i, 0], Z[labels == i, 1], label=cls, alpha=0.8)
    plt.xlabel("PC 1"); plt.ylabel("PC 2"); plt.title("Features projected with PCA")
    plt.legend(); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/4_pca.png", dpi=150); plt.close()


def plot_validation(val_results):
    names = list(val_results)
    acc = [val_results[n][0] for n in names]
    std = [val_results[n][1] for n in names]
    plt.figure(figsize=(8, 4))
    plt.barh(names, acc, xerr=std, color="tab:green", capsize=3)
    plt.ylabel("Model")
    plt.xlabel("Validation accuracy (mean +- std)"); plt.xlim(0, 1.1)
    plt.title("Model selection on the validation set")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/5_validation.png", dpi=150); plt.close()


def plot_confusion(y_true, y_pred, title, filename="6_confusion_test.png"):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues", colorbar=False)
    plt.title(title); plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{filename}", dpi=150); plt.close()


# Main pipeline
def train(data_dir):
    os.makedirs(FIG_DIR, exist_ok=True)

    # 1. data
    files, labels = list_files(data_dir)
    print(f"Found {len(files)} files: " +
          ", ".join(f"{c} = {np.sum(labels == i)}" for i, c in enumerate(CLASSES)))
    signals = [load_audio(f) for f in files]

    # 2. features
    X = np.array([extract_features(s) for s in signals])
    print(f"Feature matrix: {X.shape[0]} recordings x {X.shape[1]} features")
    plot_dataset(files, labels, signals)
    plot_spectrograms(files, labels, signals)
    plot_features(X, labels)

    # 3. split: 20 % of the files are kept aside as the test set (same class balance).
    #    The other 80 % (development set) is used for training and validation.
    idx = np.arange(len(files))
    idx_trval, idx_test = train_test_split(idx, test_size=0.2, stratify=labels,
                                           random_state=SEED)
    print(f"Split: development (train + validation) {len(idx_trval)}, test {len(idx_test)}")

    # 4a. model selection: with only ~33 development files a single validation split
    #     has 6-9 files, which is too few to compare models. Instead, every model is
    #     validated with 5-fold cross-validation repeated 10 times inside the
    #     development set (each fold: 80 % train, 20 % validation).
    val_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    val_results = {}
    for name, model in candidate_models().items():
        res = cross_validate(model, X[idx_trval], labels[idx_trval], cv=val_cv,
                             scoring="accuracy")
        val_results[name] = (res["test_score"].mean(), res["test_score"].std())
    plot_validation(val_results)
    # best mean validation accuracy, ties broken by the smaller standard deviation
    best_name = max(val_results, key=lambda n: (round(val_results[n][0], 3),
                                                 -val_results[n][1]))
    print("\nValidation accuracy (mean +- std over 50 validation folds):")
    for name, (m, s) in val_results.items():
        print(f"  {name:22s} {m:.3f} +- {s:.3f}")
    print(f"Selected model: {best_name}")

    # 4b. retrain the selected model on train + validation, evaluate once on test
    best = candidate_models()[best_name]
    best.fit(X[idx_trval], labels[idx_trval])
    y_pred = best.predict(X[idx_test])
    test = scores(labels[idx_test], y_pred)
    print("\nTest set (positive class = tram):")
    for k, v in test.items():
        print(f"  {k:9s} {v:.3f}")
    for i in idx_test:
        print(f"  {os.path.basename(files[i]):12s} true={CLASSES[labels[i]]:4s} "
              f"predicted={CLASSES[best.predict(X[i:i + 1])[0]]}")
    plot_confusion(labels[idx_test], y_pred, f"Test set, {best_name}")

    # 4c. the test set has only 9 files, so also report repeated cross-validation
    #     of the selected model on the whole dataset (a more stable estimate)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    res = cross_validate(candidate_models()[best_name], X, labels, cv=cv,
                         scoring=["accuracy", "precision", "recall"])
    print("\n5-fold cross-validation, repeated 10 times (mean +- std):")
    for k in ["accuracy", "precision", "recall"]:
        v = res[f"test_{k}"]
        print(f"  {k:9s} {v.mean():.3f} +- {v.std():.3f}")

    # 4d. which feature groups matter? same model and CV, one group at a time
    groups = {
        "MFCC mean + std": [n for n in FEATURE_NAMES if n.startswith("mfcc")],
        "Delta MFCC mean": [n for n in FEATURE_NAMES if n.startswith("dmfcc")],
        "Spectral shape": ["centroid_mean", "centroid_std", "bandwidth_mean",
                           "rolloff_mean", "flatness_mean"],
        "ZCR + RMS + low-energy": ["zcr_mean", "rms_mean", "rms_std", "low_energy_ratio"],
        "All features": FEATURE_NAMES,
    }
    print("\nFeature groups (same model, repeated 5-fold CV accuracy):")
    for g, names in groups.items():
        cols = [FEATURE_NAMES.index(n) for n in names]
        r = cross_validate(candidate_models()[best_name], X[:, cols], labels, cv=cv,
                           scoring="accuracy")["test_score"]
        print(f"  {g:24s} ({len(cols):2d} features) {r.mean():.3f} +- {r.std():.3f}")

    # final model on all data, saved for --predict
    final = candidate_models()[best_name].fit(X, labels)
    joblib.dump({"model": final, "name": best_name}, MODEL_FILE)
    print(f"\nSaved final model to {MODEL_FILE}, figures to {FIG_DIR}/")


def predict(path):
    saved = joblib.load(MODEL_FILE)
    x = extract_features(load_audio(path)).reshape(1, -1)
    label = saved["model"].predict(x)[0]
    print(f"{os.path.basename(path)} -> {CLASSES[label]}  (model: {saved['name']})")


def test(test_dir):
    """Evaluate the saved model on an external test folder.

    Every sub-folder is a class; wav files can be anywhere inside it
    (e.g. test/tram/samples/tram1.wav). Folders named like a trained class
    (bus, tram) are scored; other folders (e.g. car) are only predicted,
    because the model has never seen that class.
    """
    saved = joblib.load(MODEL_FILE)
    model = saved["model"]
    print(f"Model: {saved['name']}")
    y_true, y_pred = [], []
    for cls in sorted(os.listdir(test_dir)):
        folder = os.path.join(test_dir, cls)
        if not os.path.isdir(folder):
            continue
        files = sorted(glob.glob(os.path.join(folder, "**", "*.wav"), recursive=True))
        if not files:
            continue
        preds = [model.predict(extract_features(load_audio(f)).reshape(1, -1))[0]
                 for f in files]
        counts = ", ".join(f"{CLASSES[i]} = {preds.count(i)}" for i in range(len(CLASSES)))
        if cls in CLASSES:
            y_true += [CLASSES.index(cls)] * len(files)
            y_pred += preds
            print(f"\n{cls}: {len(files)} files, predicted as {counts}")
        else:
            print(f"\n{cls}: {len(files)} files - NOT a trained class, predicted as {counts}")
        for f, p in zip(files, preds):
            print(f"  {os.path.basename(f):14s} -> {CLASSES[p]}")

    if y_true:
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        print("\nScores on the trained classes (positive class = tram):")
        for k, v in scores(y_true, y_pred).items():
            print(f"  {k:9s} {v:.3f}")
        if len(set(y_true)) < len(CLASSES):
            print("  (only one trained class in the test folder, so accuracy = recall of "
                  "that class and precision is not meaningful)")
        os.makedirs(FIG_DIR, exist_ok=True)
        plot_confusion(y_true, y_pred, f"External test set, {saved['name']}",
                       filename="7_confusion_external.png")


# Report figures and extra statistics (--report)
def list_test_files(test_dir):
    """Like list_files, but wav files may be in nested folders (test/tram/samples/...)."""
    files, labels = [], []
    for label, cls in enumerate(CLASSES):
        found = sorted(glob.glob(os.path.join(test_dir, cls, "**", "*.wav"), recursive=True))
        files += found
        labels += [label] * len(found)
    return files, np.array(labels)


FEATURE_GROUPS = {
    "MFCC mean+std": [n for n in FEATURE_NAMES if n.startswith("mfcc")],
    "Delta MFCC": [n for n in FEATURE_NAMES if n.startswith("dmfcc")],
    "Spectral shape": ["centroid_mean", "centroid_std", "bandwidth_mean",
                       "rolloff_mean", "flatness_mean"],
    "ZCR+RMS+low-energy": ["zcr_mean", "rms_mean", "rms_std", "low_energy_ratio"],
    "All features": FEATURE_NAMES,
}


def report(data_dir, test_dir):
    """Recreate the report figures (report_figs/) and print the numbers quoted in the text."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9})
    files, y = list_files(data_dir)
    efiles, ye = list_test_files(test_dir)
    X = np.array([extract_features(load_audio(f)) for f in files])
    Xe = np.array([extract_features(load_audio(f)) for f in efiles])
    print(f"Own data: {len(files)} files, external test data: {len(efiles)} files")
    col = lambda name: FEATURE_NAMES.index(name)

    # Figure 1: spectrograms of one bus and one tram
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for i, (label, cls) in enumerate([(0, "Bus"), (1, "Tram")]):
        f = files[int(np.where(y == label)[0][0])]
        D = librosa.amplitude_to_db(np.abs(librosa.stft(load_audio(f), n_fft=N_FFT,
                                                        hop_length=HOP)), ref=np.max)
        img = librosa.display.specshow(D, sr=SR, hop_length=HOP, x_axis="time",
                                       y_axis="log", ax=ax[i], cmap="magma", vmin=-80)
        ax[i].set_title(f"{cls} ({os.path.basename(f)})")
        ax[i].set_xlabel("Time (s)"); ax[i].set_ylabel("Frequency (Hz)" if i == 0 else "")
    fig.colorbar(img, ax=ax, pad=0.02).set_label("Level (dB)")
    plt.savefig(f"{REPORT_DIR}/fig1_spectrograms.png", dpi=220, bbox_inches="tight"); plt.close()

    # Figure 2: four features, own data vs external data
    feats = [("mfcc0_mean", "MFCC 0 mean (dB)"), ("low_energy_ratio", "Energy below 250 Hz (ratio)"),
             ("rolloff_mean", "Spectral roll-off (Hz)"), ("centroid_mean", "Spectral centroid (Hz)")]
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.4))
    for a, (name, label) in zip(ax, feats):
        j = col(name)
        bp = a.boxplot([X[y == 0, j], X[y == 1, j], Xe[ye == 0, j], Xe[ye == 1, j]],
                       widths=0.6, patch_artist=True, medianprops=dict(color="black"))
        for patch, c in zip(bp["boxes"], ["#1f77b4", "#ff7f0e"] * 2):
            patch.set_facecolor(c); patch.set_alpha(0.7)
        a.set_xticks([1, 2, 3, 4], ["bus\nown", "tram\nown", "bus\next", "tram\next"], fontsize=7.5)
        a.set_ylabel(label, fontsize=8); a.set_xlabel("Class and data set", fontsize=8)
    plt.tight_layout(w_pad=0.6); plt.savefig(f"{REPORT_DIR}/fig2_features.png", dpi=220); plt.close()

    # Figure 3a: model selection (same split and CV as train())
    idx_trval, idx_test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y,
                                           random_state=SEED)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    val = {}
    for name, m in candidate_models().items():
        r = cross_validate(m, X[idx_trval], y[idx_trval], cv=cv, scoring="accuracy")["test_score"]
        val[name] = (r.mean(), r.std())
    best_name = max(val, key=lambda n: (round(val[n][0], 3), -val[n][1]))

    # Figure 3b: each feature group alone, CV on own data and external test
    groups = {}
    for g, names in FEATURE_GROUPS.items():
        cols = [col(n) for n in names]
        r = cross_validate(candidate_models()[best_name], X[:, cols], y, cv=cv,
                           scoring="accuracy")["test_score"]
        m = candidate_models()[best_name].fit(X[:, cols], y)
        groups[g] = (r.mean(), r.std(), accuracy_score(ye, m.predict(Xe[:, cols])))

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.05, 1]})
    names = list(val); pos = np.arange(len(names))
    ax[0].barh(pos, [val[n][0] for n in names], xerr=[val[n][1] for n in names],
               color="#2ca02c", capsize=2, height=0.7)
    ax[0].set_yticks(pos, names, fontsize=7.5); ax[0].invert_yaxis()
    ax[0].set_xlabel("Validation accuracy"); ax[0].set_ylabel("Model"); ax[0].set_xlim(0, 1.1)
    ax[0].set_title("(a) Model selection (50 validation folds)")
    gn = list(groups); xp = np.arange(len(gn)); w = 0.38
    ax[1].bar(xp - w / 2, [groups[g][0] for g in gn], w, yerr=[groups[g][1] for g in gn],
              capsize=2, label="Cross-validation (own data)", color="#9467bd")
    ax[1].bar(xp + w / 2, [groups[g][2] for g in gn], w,
              label="External test (other users)", color="#8c564b")
    ax[1].set_xticks(xp, gn, rotation=25, ha="right", fontsize=7.5)
    ax[1].set_ylim(0, 1.4); ax[1].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax[1].set_ylabel("Accuracy"); ax[1].set_xlabel("Feature group")
    ax[1].axhline(0.5, color="gray", ls="--", lw=0.8)
    ax[1].legend(fontsize=7, loc="upper center", frameon=False)
    ax[1].set_title(f"(b) Feature groups, {best_name}")
    plt.tight_layout(); plt.savefig(f"{REPORT_DIR}/fig3_models_features.png", dpi=220); plt.close()

    # Figure 4: confusion matrices, internal test and external test
    dev_model = candidate_models()[best_name].fit(X[idx_trval], y[idx_trval])
    final = candidate_models()[best_name].fit(X, y)
    cms = [confusion_matrix(y[idx_test], dev_model.predict(X[idx_test]), labels=[0, 1]),
           confusion_matrix(ye, final.predict(Xe), labels=[0, 1])]
    titles = [f"(a) Internal test ({len(idx_test)} files)", f"(b) External test ({len(ye)} files)"]
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.4))
    for a, cm, t in zip(ax, cms, titles):
        a.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
        for i in range(2):
            for j in range(2):
                a.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks([0, 1], CLASSES); a.set_yticks([0, 1], CLASSES)
        a.set_xlabel("Predicted class"); a.set_ylabel("True class"); a.set_title(t)
    plt.tight_layout(); plt.savefig(f"{REPORT_DIR}/fig4_confusion.png", dpi=220); plt.close()

    # Extra statistics quoted in the report text
    share = []
    for f in files:                                 # original sampling rate, mono
        s, sr0 = librosa.load(f, sr=None, mono=True)
        P = np.abs(np.fft.rfft(s)) ** 2
        share.append(P[np.fft.rfftfreq(len(s), 1 / sr0) < 5000].sum() / P.sum())
    print(f"\nShare of energy below 5 kHz (median over own files): {np.median(share) * 100:.0f} %")

    print("\nFeature medians on own data (bus / tram):")
    for name in ["low_energy_ratio", "centroid_mean", "mfcc0_mean"]:
        print(f"  {name:18s} {np.median(X[y == 0, col(name)]):9.2f} / "
              f"{np.median(X[y == 1, col(name)]):9.2f}")
    a, b = X[y == 0, col("mfcc0_mean")], X[y == 1, col("mfcc0_mean")]
    d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    print(f"Cohen's d for MFCC 0 mean (bus vs tram): {abs(d):.2f}")

    print(f"\nSelected model: {best_name}")
    print("Feature groups (CV on own data / external test accuracy):")
    for g, (m, s, e) in groups.items():
        print(f"  {g:20s} {m:.3f} +- {s:.3f} / {e:.3f}")

    p = final.predict_proba(Xe)[:, 1]               # probability of the tram class
    print(f"\nExternal test: highest tram probability given to a bus: {p[ye == 0].max():.3f}")
    print(f"Median energy below 250 Hz of the external trams: "
          f"{np.median(Xe[ye == 1, col('low_energy_ratio')]):.2f}")
    print("External trams (tram probability, energy below 250 Hz):")
    for f, pp, yy, le in zip(efiles, p, ye, Xe[:, col("low_energy_ratio")]):
        if yy == 1:
            print(f"  {os.path.basename(f):12s} {pp:.3f}  {le:.2f}  {'WRONG' if pp < 0.5 else ''}")
    print(f"\nSaved report figures to {REPORT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tram vs. bus sound classifier")
    parser.add_argument("--data", help="folder with bus/ and tram/ sub-folders")
    parser.add_argument("--predict", help="wav file to classify with the saved model")
    parser.add_argument("--test", help="folder with class sub-folders to evaluate the saved model")
    parser.add_argument("--report", action="store_true",
                        help="recreate the report figures (needs --data and --test folders)")
    args = parser.parse_args()
    if args.report:
        report(args.data or "tram_bus", args.test or "test")
    elif args.predict:
        predict(args.predict)
    elif args.test:
        test(args.test)
    else:
        train(args.data or "tram_bus")
