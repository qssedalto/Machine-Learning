import numpy as np
from io import BytesIO
from PIL import Image, ImageFilter  # 图像处理与高斯模糊

CORRUPTIONS = ("noise", "blur", "occlusion")
EXTRA = ("noise_low", "noise_high", "blur_low", "blur_high",
         "occlusion_low", "occlusion_high", "mixed", "jpeg")


def noisy(image, sigma, seed=42):
    a = np.asarray(image, dtype=np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, a.shape)  # 生成高斯随机噪声
    return Image.fromarray(np.clip(a + noise, 0, 255).astype(np.uint8))


def blurred(image, radius):
    return image.filter(ImageFilter.GaussianBlur(
        max(image.size) * radius / 128))  # 按图像尺寸缩放模糊半径


def occluded(image, fraction):
    a = np.array(image)
    h, w = a.shape[:2]
    lo, hi = (1 - fraction) / 2, (1 + fraction) / 2
    a[int(h*lo):int(h*hi), int(w*lo):int(w*hi)] = 127  # 中央灰色遮挡
    return Image.fromarray(a)


def medium(image, condition):
    if condition == "clean":
        return image
    if condition == "noise":
        return noisy(image, 20)
    if condition == "blur":
        return blurred(image, 2)
    if condition == "occlusion":
        return occluded(image, 0.375)


def variants(image):
    yield "noise_low", noisy(image, 10)
    yield "noise_high", noisy(image, 40)
    yield "blur_low", blurred(image, 1)
    yield "blur_high", blurred(image, 4)
    yield "occlusion_low", occluded(image, 0.1875)
    yield "occlusion_high", occluded(image, 0.5625)
    yield "mixed", blurred(noisy(image, 20), 2)  # 混合扰动

    buf = BytesIO()
    image.save(buf, "JPEG", quality=15)  # JPEG 压缩扰动
    buf.seek(0)
    with Image.open(buf) as jpeg:
        yield "jpeg", jpeg.convert("RGB")
