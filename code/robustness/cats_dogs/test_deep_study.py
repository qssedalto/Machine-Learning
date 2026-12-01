"""Optional CNN tests; no network access or pretrained weight download."""
import unittest
try:
    import torch
    import torchvision
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"Optional CNN dependencies absent")
class DeepTests(unittest.TestCase):
    def test_medium_deterministic(self):
        import numpy as np
        from PIL import Image, ImageFilter
        from image_data import medium, CORRUPTIONS, variants, EXTRA
        a=np.random.default_rng(42).integers(0,256,(31,45,3),dtype=np.uint8)
        im=Image.fromarray(a)
        np.testing.assert_array_equal(np.asarray(medium(im,"clean")),a)
        np.testing.assert_array_equal(np.asarray(medium(im,"blur")),
            np.asarray(im.filter(ImageFilter.GaussianBlur(max(im.size)*2.0/128))))
        expected=a.copy()
        h,w=a.shape[:2]
        expected[5*h//16:11*h//16,5*w//16:11*w//16]=127
        np.testing.assert_array_equal(np.asarray(medium(im,"occlusion")),expected)
        for k in CORRUPTIONS:
            np.testing.assert_array_equal(np.asarray(medium(im,k)),np.asarray(medium(im,k)))
        self.assertEqual(tuple(k for k,_ in variants(im)),EXTRA)

    def test_cache_batch_alignment(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from PIL import Image
        from deep_features import build_cache,DIM
        class Fake:
            identity={"test":True}
            device="cpu"
            batch_size=3
            workers=2
            prefetch_batches=2
            def transform(self,im):
                return np.asarray(im).mean()
            def embed(self,values):
                return np.tile(np.asarray(values,dtype=np.float32)[:,None],(1,DIM))
        records=[("a",-1),("b",1)]
        def read(n):return Image.new("RGB",(10,10),(10,10,10) if n=="a" else (20,20,20))
        with tempfile.TemporaryDirectory() as tmp:
            args=(records,read,"digest",("clean","blur"),Fake(),Path(tmp),"test")
            x=build_cache(*args)
            np.testing.assert_array_equal(x["clean"][:,0],[10,20])
            y=build_cache(*args)
            np.testing.assert_array_equal(x["blur"],y["blur"])
    def test_ordered_prefetch(self):
        from deep_features import ordered_prefetch
        self.assertEqual(list(ordered_prefetch(lambda i:i*i,range(19),4,5)),
                         [i*i for i in range(19)])
        def fail(i):
            if i==3:
                raise ValueError("worker failed")
            return i
        with self.assertRaisesRegex(ValueError,"worker failed"):
            list(ordered_prefetch(fail,range(10),2,4))
    def test_latest_preparation(self):
        from types import SimpleNamespace
        import numpy as np
        from training_data import prepare
        from image_data import CORRUPTIONS
        rng=np.random.default_rng(42)
        X=rng.normal(size=(20,8))
        raw={"clean":X, **{k:X+rng.normal(size=X.shape)*.1 for k in CORRUPTIONS}}
        tr=np.arange(15); va=np.arange(15,20)
        p=prepare(raw,tr,va,SimpleNamespace(components=4,seed=42))
        clean,aug,views,A,pca,scaler,transform=p
        self.assertEqual(clean.shape,(15,4))
        self.assertEqual(aug.shape,(15,4))
        self.assertEqual(A.shape,(4,4))
        np.testing.assert_allclose(pca.mean_,X[tr].mean(axis=0))
        np.testing.assert_allclose(views["clean"],transform(X[va]))
        self.assertEqual(set(views),set(raw))
