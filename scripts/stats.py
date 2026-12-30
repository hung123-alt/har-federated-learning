"""Week 1 statistics for UCI HAR (Person A deliverable).

Outputs:
- results/tables/counts_by_subject_label.csv  (train, one row per subject x label)
- results/tables/counts_by_split_label.csv    (train/test totals per label)
- results/figures/fig1_samples_by_subject_label.png (stacked bars, train subjects)
- prints a short summary to stdout
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from har_data import ACTIVITY_LABELS, load_all


def write_counts_by_subject_label(path: Path, split: str, y: np.ndarray, subject: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subjects = sorted(np.unique(subject).tolist())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "subject", "activity_id", "activity", "n_samples"])
        for s in subjects:
            mask = subject == s
            for idx, name in enumerate(ACTIVITY_LABELS):
                w.writerow([split, int(s), idx + 1, name, int(np.sum(mask & (y == idx)))])


def write_counts_by_split_label(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "activity_id", "activity", "n_samples", "n_subjects"])
        for split in ("train", "test"):
            y, subject = data[f"y_{split}"], data[f"subject_{split}"]
            for idx, name in enumerate(ACTIVITY_LABELS):
                w.writerow([split, idx + 1, name, int(np.sum(y == idx)), int(len(np.unique(subject)))])


def plot_samples_by_subject_label(path: Path, y: np.ndarray, subject: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subjects = sorted(np.unique(subject).tolist())
    counts = np.zeros((len(subjects), len(ACTIVITY_LABELS)), dtype=int)
    for i, s in enumerate(subjects):
        for j in range(len(ACTIVITY_LABELS)):
            counts[i, j] = int(np.sum((subject == s) & (y == j)))

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bottom = np.zeros(len(subjects))
    for j, name in enumerate(ACTIVITY_LABELS):
        ax.bar([str(s) for s in subjects], counts[:, j], bottom=bottom, label=name)
        bottom += counts[:, j]
    ax.set_xlabel("Subject (client in FedAvg simulation)")
    ax.set_ylabel("Number of windows")
    ax.set_title("UCI HAR train: samples per activity by subject")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Week 1 UCI HAR statistics.")
    parser.add_argument("--data-dir", default=None, help="Folder containing train/ and test/")
    args = parser.parse_args()

    data = load_all(args.data_dir)
    tables = ROOT / "results" / "tables"
    figures = ROOT / "results" / "figures"

    write_counts_by_subject_label(tables / "counts_by_subject_label.csv", "train", data["y_train"], data["subject_train"])
    write_counts_by_split_label(tables / "counts_by_split_label.csv", data)
    plot_samples_by_subject_label(figures / "fig1_samples_by_subject_label.png", data["y_train"], data["subject_train"])

    for split in ("train", "test"):
        X, y, subject = data[f"X_{split}"], data[f"y_{split}"], data[f"subject_{split}"]
        print(f"{split}: X={X.shape}, subjects={len(np.unique(subject))} {sorted(np.unique(subject).tolist())}")
        print(f"{split}: label counts={np.bincount(y, minlength=6).tolist()}")
    print(f"Wrote: {tables / 'counts_by_subject_label.csv'}")
    print(f"Wrote: {tables / 'counts_by_split_label.csv'}")
    print(f"Wrote: {figures / 'fig1_samples_by_subject_label.png'}")


if __name__ == "__main__":
    main()
