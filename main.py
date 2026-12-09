"""
Left/right fist motor imagery on PhysioNet EEGBCI.

Improvements over v1:
  * Trains on real-movement runs (3, 7, 11) + imagery runs (4, 8, 12).
    Same left/right labels, stronger ERD, 2x the trials.
  * Always tests on a held-out IMAGERY run (leave-one-imagery-run-out).
  * Compares CSP+LDA and Riemannian tangent-space + logistic regression.
  * Compares a few time windows.

Needs: pip install mne scikit-learn pyriemann
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import mne
from mne.datasets import eegbci
from mne.decoding import CSP
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

try:
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
    HAVE_RIEMANN = True
except ImportError:
    HAVE_RIEMANN = False
    print("pyriemann not installed -> skipping Riemannian models")

mne.set_log_level("ERROR")

SUBJECTS = range(1, 11)          # use range(1, 110) for everyone
IMAGERY_RUNS = [4, 8, 12]
REAL_RUNS = [3, 7, 11]
MOTOR = ["FC3", "FC1", "FCz", "FC2", "FC4",
         "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
         "CP3", "CP1", "CPz", "CP2", "CP4"]
SFREQ = 160.0

# (name, start_s, stop_s) relative to cue; epochs are cut 0.5-3.5 s after cue
WINDOWS = [("0.5-3.5s", 0.5, 3.5), ("0.5-2.5s", 0.5, 2.5), ("1.0-3.0s", 1.0, 3.0)]
TMIN = 0.5


def load_run(subject, run):
    path = eegbci.load_data(subject, [run], update_path=True)[0]
    raw = mne.io.read_raw_edf(path, preload=True)
    eegbci.standardize(raw)
    raw.set_montage("standard_1005")
    raw.set_eeg_reference("average")
    raw.filter(8, 30, fir_design="firwin", skip_by_annotation="edge")
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2})
    epochs = mne.Epochs(raw, events, {"left": 1, "right": 2},
                        tmin=TMIN, tmax=3.5, baseline=None,
                        picks=MOTOR, preload=True)
    return epochs.get_data(), epochs.events[:, -1] - 1


def crop(X, start, stop):
    i0 = int(round((start - TMIN) * SFREQ))
    i1 = int(round((stop - TMIN) * SFREQ)) + 1
    return X[:, :, i0:i1]


def models():
    m = {
        "CSP2+LDA": make_pipeline(
            CSP(n_components=2, reg="ledoit_wolf", log=True),
            LDA(solver="lsqr", shrinkage="auto")),
        "CSP4+LDA": make_pipeline(
            CSP(n_components=4, reg="ledoit_wolf", log=True),
            LDA(solver="lsqr", shrinkage="auto")),
        "CSP6+LDA": make_pipeline(
            CSP(n_components=6, reg="ledoit_wolf", log=True),
            LDA(solver="lsqr", shrinkage="auto")),
    }
    if HAVE_RIEMANN:
        m["Riemann TS+LR"] = make_pipeline(
            Covariances(estimator="oas"),
            TangentSpace(metric="riemann"),
            LogisticRegression(C=0.1, max_iter=1000))
    return m


# ---------------- load everything once ----------------
data = {}
for s in SUBJECTS:
    print(f"Loading subject {s}")
    data[s] = {
        "imagery": {r: load_run(s, r) for r in IMAGERY_RUNS},
        "real": {r: load_run(s, r) for r in REAL_RUNS},
    }


def evaluate(model, subject, win, use_real):
    """Leave-one-imagery-run-out accuracy for one subject."""
    d = data[subject]
    accs = []
    for test_run in IMAGERY_RUNS:
        train = [d["imagery"][r] for r in IMAGERY_RUNS if r != test_run]
        if use_real:
            train += list(d["real"].values())
        Xtr = np.concatenate([crop(X, *win) for X, _ in train])
        ytr = np.concatenate([y for _, y in train])
        Xte, yte = d["imagery"][test_run]
        Xte = crop(Xte, *win)
        m = clone(model).fit(Xtr, ytr)
        accs.append((m.predict(Xte) == yte).mean())
    return np.mean(accs)


# ---------------- run the comparison grid ----------------
results = {}
for win_name, a, b in WINDOWS:
    for use_real in (False, True):
        for name, model in models().items():
            accs = [evaluate(model, s, (a, b), use_real) for s in SUBJECTS]
            key = (win_name, "imagery+real" if use_real else "imagery only", name)
            results[key] = accs
            print(f"{win_name:9s} | {key[1]:13s} | {name:14s} | "
                  f"mean {np.mean(accs)*100:5.1f}%")

best = max(results, key=lambda k: np.mean(results[k]))
print("\nBest configuration:", best)
for s, acc in zip(SUBJECTS, results[best]):
    print(f"  subject {s:3d}: {acc*100:.1f}%")
print(f"  mean: {np.mean(results[best])*100:.1f}%")
print("\nNote: picking the best config on the same test runs is optimistic. "
      "For a clean number, choose the config on some subjects and report on others.")

ranked = sorted(
    results,
    key=lambda k: np.mean(results[k])
)

labels = [" | ".join(k) for k in ranked]
means = [np.mean(results[k])*100 for k in ranked]

ranked = sorted(results, key=lambda k: np.mean(results[k]))

labels = [" | ".join(k) for k in ranked]
accuracy = [np.mean(results[k]) * 100 for k in ranked]

plt.figure(figsize=(12, 10))
plt.barh(labels, accuracy)
plt.axvline(50, color="red", linestyle="--",
            label="Random guessing")

plt.xlabel("Mean Accuracy (%)")
plt.title("Classification Accuracy Across Models")
plt.xlim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig("model_accuracy.png", dpi=300)
plt.close()
print("Saved model_accuracy.png", flush=True)

subject_acc = np.array(results[best]) * 100

plt.figure(figsize=(10, 5))
plt.bar(list(SUBJECTS), subject_acc)

plt.axhline(np.mean(subject_acc), color="green",
            linestyle="--", label="Mean accuracy")

plt.axhline(50, color="red",
            linestyle="--", label="Random guessing")

plt.xlabel("Subject")
plt.ylabel("Accuracy (%)")
plt.title("Best Model Accuracy Across Subjects")
plt.ylim(0, 100)
plt.xticks(list(SUBJECTS))
plt.legend()
plt.tight_layout()

plt.savefig("subject_accuracy.png", dpi=300)
plt.close()
print("Saved subject_accuracy.png", flush=True)

model_names = list(models().keys())
win = best[0]

imagery = [
    np.mean(results[(win, "imagery only", name)]) * 100
    for name in model_names
]

combined = [
    np.mean(results[(win, "imagery+real", name)]) * 100
    for name in model_names
]

x = np.arange(len(model_names))
width = 0.35

plt.figure(figsize=(10, 5))

plt.bar(x - width/2, imagery, width,
        label="Imagery Only")

plt.bar(x + width/2, combined, width,
        label="Imagery + Actual Movement")

plt.axhline(50, color="red", linestyle="--",
            label="Random guessing")

plt.xticks(x, model_names)
plt.ylabel("Accuracy (%)")
plt.title(f"Effect of Training Data ({win})")
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig("training_comparison.png", dpi=300)
plt.close()
print("Saved training_comparison.png", flush=True)