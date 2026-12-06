import numpy as np
import torch  # PyTorch 深度学习框架
from itertools import islice
from PIL import ImageOps
from torchvision.models import resnet18, ResNet18_Weights  # 预训练 ResNet-18
from image_data import CORRUPTIONS, EXTRA, medium, variants

DIM = 512  # 深度特征维度
VIEWS = ("clean", *CORRUPTIONS)


class Encoder:
    def __init__(self):
        self.weights = ResNet18_Weights.IMAGENET1K_V1  # ImageNet 预训练权重
        self.transform = self.weights.transforms()  # 图像预处理
        self.model = resnet18(weights=self.weights)
        self.model.fc = torch.nn.Identity()  # 移除分类层，保留512维特征
        self.model.eval().requires_grad_(False)  # 冻结网络参数

    @torch.inference_mode()
    def embed(self, tensors):
        x = torch.stack(tensors)  # 构建批量输入张量
        return self.model(x).numpy().astype(np.float32)  # 提取深度特征


def extract_features(images, conditions=VIEWS, batch_size=32):
    encoder = Encoder()
    X = {c: np.empty((len(images), DIM), dtype=np.float32)
         for c in conditions}  # 初始化各扰动条件的特征矩阵

    def prepare():
        for i, image in enumerate(images):
            image = ImageOps.exif_transpose(image).convert("RGB")
            extras = dict(variants(image)) if any(c in EXTRA for c in conditions) else {}

            for c in conditions:
                view = extras[c] if c in EXTRA else medium(image, c)  # 生成扰动图像
                yield c, i, encoder.transform(view)  # 图像预处理

    source = prepare()
    while batch := list(islice(source, batch_size)):
        z = encoder.embed([tensor for _, _, tensor in batch])  # 批量特征提取
        for (c, i, _), v in zip(batch, z):
            X[c][i] = v  # 保持原始图像与扰动图像的特征对齐

    return X


def stratified_sample(images, y, per_class, seed=42):
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    indices = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(y == c), per_class, replace=False)
        for c in (-1, 1)
    ]))  # 按类别进行无放回随机抽样

    return [images[i] for i in indices], y[indices]
