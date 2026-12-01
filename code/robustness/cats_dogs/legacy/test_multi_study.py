import unittest
import cvxpy as cp
import numpy as np
from PIL import Image
from multi_model import solve_union
from robust_model import solve,critical_radius
from external_oxford import hashes,match
from collections import defaultdict

class MultiTests(unittest.TestCase):
    def test_single_shape_equivalence(self):
        if "CLARABEL" not in cp.installed_solvers():
            self.skipTest("CLARABEL unavailable")
        X=np.array([[-2.,0.],[-1.,1.],[1.,-1.],[2.,0.]])
        y=np.array([-1,-1,1,1]);A=np.diag([1.,2.])
        w,b,info=solve_union(X,y,10,.1,[A], "CLARABEL")
        w2,b2,info2=solve(X,y,10,.1*critical_radius(X,y,A),"CLARABEL",A)
        np.testing.assert_allclose(w,w2,atol=1e-4)
        self.assertAlmostEqual(info["objective"],info2["objective"],places=5)
    def test_duplicate(self):
        im=Image.new("RGB",(10,20),"red")
        e,h=hashes(im)
        self.assertEqual(match(e,h,({e:"cat.0.jpg"},{})),("exact","cat.0.jpg"))
        buckets=defaultdict(list)
        for j in range(4):
            buckets[j,(h>>(16*j))&65535].append((h,"cat.0.jpg"))
        self.assertEqual(match(b"other",h^1,({},buckets)),("near","cat.0.jpg"))
