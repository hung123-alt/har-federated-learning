from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

DATA = Path("UCI HAR Dataset")

def load(split):
    p = DATA / split
    X = np.loadtxt(p / f"X_{split}.txt", dtype=np.float32)
    y = np.loadtxt(p / f"y_{split}.txt", dtype=int) - 1
    s = np.loadtxt(p / f"subject_{split}.txt", dtype=int)
    return X, y, s

if __name__ == "__main__":
    X, y, s = load("train")
    Xt, yt, st = load("test")
    assert not set(s) & set(st)
    print(X.shape, np.unique(s), np.bincount(y))
    m = LogisticRegression(max_iter=1000)
    m.fit(X, y)
    print(classification_report(yt, m.predict(Xt), zero_division=0))