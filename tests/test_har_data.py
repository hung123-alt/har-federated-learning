import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from har_data import load_all, load_split


def make_split(root: Path, split: str, n: int = 6, subjects=None) -> None:
    folder = root / split
    folder.mkdir(parents=True)
    X = np.zeros((n, 561), dtype=np.float32)
    y = np.arange(1, n + 1, dtype=int)
    if subjects is None:
        subjects = np.arange(1, n + 1, dtype=int)
    np.savetxt(folder / f"X_{split}.txt", X)
    np.savetxt(folder / f"y_{split}.txt", y, fmt="%d")
    np.savetxt(folder / f"subject_{split}.txt", subjects, fmt="%d")


class HarDataTests(unittest.TestCase):
    def test_load_split_shape_and_zero_based_labels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            make_split(root, "train")

            X, y, subject = load_split(root, "train")

            self.assertEqual(X.shape, (6, 561))
            self.assertEqual(y.tolist(), [0, 1, 2, 3, 4, 5])
            self.assertEqual(subject.tolist(), [1, 2, 3, 4, 5, 6])

    def test_load_all_rejects_subject_overlap(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            make_split(root, "train", subjects=[1, 2, 3, 4, 5, 6])
            make_split(root, "test", subjects=[6, 7, 8, 9, 10, 11])

            with self.assertRaisesRegex(ValueError, "Subject overlap"):
                load_all(root)

    def test_load_all_accepts_subject_disjoint_splits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            make_split(root, "train", subjects=[1, 2, 3, 4, 5, 6])
            make_split(root, "test", subjects=[7, 8, 9, 10, 11, 12])

            data = load_all(root)

            self.assertEqual(
                set(data["subject_train"].tolist()) & set(data["subject_test"].tolist()),
                set(),
            )

    def test_load_split_rejects_mismatched_row_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            make_split(root, "train")
            np.savetxt(root / "train" / "y_train.txt", np.arange(1, 6), fmt="%d")

            with self.assertRaisesRegex(ValueError, "Mismatched rows"):
                load_split(root, "train")

    def test_load_split_rejects_wrong_feature_count(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            make_split(root, "train")
            np.savetxt(root / "train" / "X_train.txt", np.zeros((6, 560)))

            with self.assertRaisesRegex(ValueError, "Expected X shape"):
                load_split(root, "train")

    def test_load_split_rejects_bad_split(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                load_split(directory, "validation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
