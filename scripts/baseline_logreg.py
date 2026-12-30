"""Centralized Logistic Regression baseline on the original UCI HAR test split.

This is a Week 1/2 smoke test: it proves the data pipeline is correct before
any MLP or FedAvg code is written. The test subjects are disjoint from train.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from har_data import ACTIVITY_LABELS, load_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Logistic Regression on UCI HAR train, evaluate on test.")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--max-iter", type=int, default=1000)
    args = parser.parse_args()

    data = load_all(args.data_dir)
    X, y = data["X_train"], data["y_train"]
    Xt, yt = data["X_test"], data["y_test"]

    model = LogisticRegression(max_iter=args.max_iter)
    model.fit(X, y)
    pred = model.predict(Xt)

    acc = accuracy_score(yt, pred)
    macro_f1 = f1_score(yt, pred, average="macro")
    print(f"LogisticRegression accuracy={acc:.4f} macro_f1={macro_f1:.4f}")
    print(classification_report(yt, pred, target_names=ACTIVITY_LABELS, zero_division=0))

    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(yt, pred)
    header = "true\\pred," + ",".join(ACTIVITY_LABELS)
    lines = [header]
    for i, name in enumerate(ACTIVITY_LABELS):
        lines.append(name + "," + ",".join(str(int(v)) for v in cm[i]))
    (out_dir / "baseline_logreg_confusion_matrix.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "baseline_logreg_metrics.txt").write_text(
        f"accuracy={acc:.4f}\nmacro_f1={macro_f1:.4f}\n", encoding="utf-8"
    )
    print(f"Wrote: {out_dir / 'baseline_logreg_confusion_matrix.csv'}")
    print(f"Wrote: {out_dir / 'baseline_logreg_metrics.txt'}")


if __name__ == "__main__":
    main()
