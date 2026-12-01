import unittest
from io import BytesIO
import numpy as np
from PIL import Image
import cvxpy as cp

from fused_features import fused_features, DIMENSION, CORRUPTIONS
from robust_model import critical_radius, uncertainty_shape, solve


class StudyTests(unittest.TestCase):
    def test_features(self):
        image = BytesIO()
        Image.new("RGB", (31, 51), (120, 80, 40)).save(image, "PNG")
        for c in (None, *CORRUPTIONS):
            image.seek(0)
            x = fused_features(image, c)
            self.assertEqual(x.shape, (DIMENSION,))
            self.assertTrue(np.isfinite(x).all())

    def test_critical_radius(self):
        X = np.array([[-2., 0.], [-1., 1.], [1., -1.], [2., 0.]])
        y = np.array([-1, -1, 1, 1])
        A = uncertainty_shape([X*.1])
        self.assertTrue(np.all(np.linalg.eigvalsh(A) > 0))
        for shape in (None, A):
            rho = critical_radius(X, y, shape)
            if "CLARABEL" in cp.installed_solvers():
                w, _, _ = solve(X, y, 10, 1.2*rho, "CLARABEL", shape)
                self.assertLess(np.linalg.norm(w), 1e-4)
                w, _, _ = solve(X, y, 10, .1*rho, "CLARABEL", shape)
                self.assertGreater(np.linalg.norm(w), 1e-3)


if __name__ == "__main__":
    unittest.main()
