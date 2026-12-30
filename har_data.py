"""Load UCI HAR subject-disjoint train/test splits.

Each row of X, y and subject describes the same 2.56-second window.
Labels in the source files are 1..6; this module converts them to 0..5.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ACTIVITY_LABELS = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

DEFAULT_CANDIDATES = [
    Path(os.environ.get("UCI_HAR_DIR", "")),
    Path(r"D:\dowload\human+activity+recognition+using+smartphones\UCI HAR Dataset\UCI HAR Dataset"),
    Path("UCI HAR Dataset"),
    Path("data/UCI HAR Dataset"),
]


def find_dataset_dir(explicit: str | Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    candidates.extend(DEFAULT_CANDIDATES)

    for candidate in candidates:
        if candidate and (candidate / "train" / "X_train.txt").exists():
            return candidate
    searched = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        "Could not find UCI HAR Dataset (train/X_train.txt). "
        f"Set UCI_HAR_DIR or pass --data-dir. Searched:\n{searched}"
    )


def load_split(data_dir: str | Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    folder = Path(data_dir) / split
    X = np.loadtxt(folder / f"X_{split}.txt", dtype=np.float32)
    y = np.loadtxt(folder / f"y_{split}.txt", dtype=int) - 1
    subject = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
    if not (len(X) == len(y) == len(subject)):
        raise ValueError(f"Mismatched rows in {split}: X={len(X)}, y={len(y)}, subject={len(subject)}")
    if X.ndim != 2 or X.shape[1] != 561:
        raise ValueError(f"Expected X shape (n, 561), got {X.shape} for {split}")
    if set(np.unique(y)) - set(range(6)):
        raise ValueError(f"Unexpected labels in {split}: {sorted(np.unique(y))}")
    return X, y, subject


def load_all(data_dir: str | Path | None = None):
    root = find_dataset_dir(data_dir)
    result = {"data_dir": root}
    for split in ("train", "test"):
        X, y, subject = load_split(root, split)
        result[f"X_{split}"] = X
        result[f"y_{split}"] = y
        result[f"subject_{split}"] = subject
    overlap = set(result["subject_train"].tolist()) & set(result["subject_test"].tolist())
    if overlap:
        raise ValueError(f"Subject overlap between train and test: {sorted(overlap)}")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check the UCI HAR dataset layout.")
    parser.add_argument("--data-dir", default=None, help="Folder containing train/ and test/")
    args = parser.parse_args()

    data = load_all(args.data_dir)
    for split in ("train", "test"):
        X, y, subject = data[f"X_{split}"], data[f"y_{split}"], data[f"subject_{split}"]
        print(f"{split}: X={X.shape} subjects={sorted(np.unique(subject).tolist())}")
        print(f"{split}: label counts (0..5)={np.bincount(y, minlength=6).tolist()}")
    print("OK: subject-disjoint UCI HAR split loaded successfully.")
