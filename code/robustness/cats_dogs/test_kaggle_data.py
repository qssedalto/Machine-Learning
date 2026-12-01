import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from io import BytesIO

from experiment import features
from kaggle_data import load_kaggle


class KaggleArchiveTest(unittest.TestCase):
    def test_zip_cache_and_sampling(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = BytesIO()
            Image.new("RGB", (80, 50), (30, 40, 50)).save(image, format="JPEG")
            archive = root / "train.zip"
            with ZipFile(archive, "w") as z:
                for species in ("cat", "dog"):
                    for i in range(6):
                        z.writestr(f"train/{species}.{i}.jpg", image.getvalue())
                z.writestr("train/dog.99.jpg", b"invalid image")
                z.writestr("test1/1.jpg", image.getvalue())
            X, y, names, skipped, digest = load_kaggle(archive, root / "cache", 0, 42, features)
            self.assertEqual(X.shape, (12, 1764))
            self.assertEqual(skipped, ["dog.99.jpg"])
            self.assertEqual(len(set(names)), 12)

            def unexpected(_):
                raise AssertionError("Cache should be reused")

            small, labels, _, _, digest2 = load_kaggle(archive, root / "cache", 5, 42, unexpected)
            self.assertEqual(small.shape, (10, 1764))
            self.assertEqual(np.sum(labels == 1), 5)
            self.assertEqual(digest, digest2)


if __name__ == "__main__":
    unittest.main()
