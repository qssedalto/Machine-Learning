import unittest
import numpy as np
from PIL import Image
from types import SimpleNamespace
from image_data import medium, CORRUPTIONS, variants, EXTRA
from training_data import prepare


class DeepTests(unittest.TestCase):

    def test_medium_deterministic(self):
        a = np.random.default_rng(42).integers(
            0, 256, (31, 45, 3), dtype=np.uint8)
        im = Image.fromarray(a)

        np.testing.assert_array_equal(np.asarray(medium(im, "clean")), a)

        for k in CORRUPTIONS:
            np.testing.assert_array_equal(
                np.asarray(medium(im, k)),
                np.asarray(medium(im, k)))  # 验证扰动的确定性

        self.assertEqual(tuple(k for k, _ in variants(im)), EXTRA)


    def test_preparation(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(20, 8))
        raw = {"clean": X, **{
            k: X + rng.normal(size=X.shape)*.1 for k in CORRUPTIONS}}

        tr, va = np.arange(15), np.arange(15, 20)
        p = prepare(raw, tr, va, SimpleNamespace(components=4, seed=42))
        clean, aug, views, A, pca, scaler, transform = p

        self.assertEqual(clean.shape, (15, 4))
        self.assertEqual(aug.shape, (15, 4))
        self.assertEqual(A.shape, (4, 4))

        np.testing.assert_allclose(pca.mean_, X[tr].mean(axis=0))  # 检查PCA是否仅使用训练集
        np.testing.assert_allclose(views["clean"], transform(X[va]))
        self.assertEqual(set(views), set(raw))
