import unittest
import numpy as np
from PIL import Image
from ellipsoid_study import holm, choose_threshold, bootstrap_means, configs
from robust_model import uncertainty_shape
from severity_data import variants, EXTRA
from fused_features import describe_image, DIMENSION


class EllipsoidStudyTest(unittest.TestCase):
    def test_shrinkage(self):
        D=np.array([[1.,2.],[2.,4.]])
        np.testing.assert_allclose(uncertainty_shape([D],1.),np.eye(2))
        self.assertTrue(np.all(np.linalg.eigvalsh(uncertainty_shape([D],.025))>0))
    def test_holm(self):
        np.testing.assert_allclose(holm([.03,.01,.2]),[.06,.03,.2])
    def test_threshold(self):
        y=np.array([-1,-1,1,1])
        s=np.array([-2.,-1.,1.,2.])
        t=choose_threshold(y,{k:s for k in ("clean","noise","blur","occlusion")},.02)
        self.assertEqual(t,0.)
        np.testing.assert_allclose(bootstrap_means(np.ones(4),y,100,42),[1,1])
    def test_severity(self):
        image=Image.new("RGB",(40,50),(50,90,120))
        vv=dict(variants(image))
        self.assertEqual(tuple(vv),EXTRA)
        for im in vv.values():
            self.assertEqual(describe_image(im).shape,(DIMENSION,))
