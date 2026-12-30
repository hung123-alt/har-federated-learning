import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from har_data import load_split


def make_split(root: Path, split: str, n: int = 6) -> None:
    folder = root / split
    folder.mkdir(parents=True)
    X = np.zeros((n, 561), dtype=np.float32)
    y = np.arange(1, n + 1, dtype=int)
    s = np.array([1, 2, 3, 4, 5, 6], dtype=int)
    np.savetxt(folder / f"X_{split}.txt", X)
    np.savetxt(folder / f"y_{split}.txt", y, fmt="%d")
    np.savetxt(folder / f"subject_{split}.txt", s, fmt="%d")


def test_load_split_converts_labels_to_zero_based(tmp_path):
    make_split(tmp_path, "train")
    X, y, s = load_split(tmp_path, "train")
    assert X.shape == (6, 561)
    assert y.tolist() == [0, 1, 2, 3, 4, 5]
    assert s.tolist() == [1, 2, 3, 4, 5, 6]


def test_load_split_rejects_bad_split(tmp_path):
    with pytest.raises(ValueError):
        load_split(tmp_path, "validation")
