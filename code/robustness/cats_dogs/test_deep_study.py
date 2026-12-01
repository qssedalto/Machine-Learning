"""Optional CNN tests; no network access or pretrained weight download."""
import unittest
try:
    import torch
    import torchvision
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"Optional CNN dependencies absent")
class DeepTests(unittest.TestCase):
    def test_medium_matches_original(self):
        from io import BytesIO
        import numpy as np
        from PIL import Image
        from deep_features import medium,VIEWS
        from fused_features import corrupted_image
        im=Image.fromarray(np.random.default_rng(42).integers(0,256,(31,45,3),dtype=np.uint8))
        buf=BytesIO();im.save(buf,"PNG")
        for k in VIEWS:
            buf.seek(0)
            np.testing.assert_array_equal(np.asarray(medium(im,k)),
                np.asarray(corrupted_image(buf,None if k=="clean" else k)))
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
