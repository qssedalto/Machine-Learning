"""Image perturbations, archive identity and cross-dataset duplicate checks."""  # 模块说明：图像扰动、数据集标识及跨数据集去重检查
import hashlib  # 导入哈希计算库
import re  # 导入正则表达式库
from collections import defaultdict  # 导入支持默认值的字典
from io import BytesIO  # 导入内存二进制缓冲区
from pathlib import PurePosixPath  # 处理 ZIP 内部的 POSIX 路径
from zipfile import ZipFile  # 导入 ZIP 压缩包读取工具

import numpy as np  # 导入 NumPy，用于像素数组运算
from PIL import Image, ImageOps, ImageFilter  # 导入图像处理、方向校正和滤镜工具
from tqdm import tqdm  # 导入进度条工具

CORRUPTIONS = ("noise", "blur", "occlusion")  # 定义三种主要图像扰动
EXTRA = ("noise_low", "noise_high", "blur_low", "blur_high",  # 定义低、高强度噪声及模糊
         "occlusion_low", "occlusion_high", "mixed", "jpeg")  # 定义不同强度遮挡、混合扰动及 JPEG 压缩


def archive_hash(path):  # 定义数据集压缩包哈希计算函数
    with path.open("rb") as f:  # 以二进制只读模式打开文件
        return hashlib.file_digest(f, "sha256").hexdigest()  # 计算整个文件的 SHA-256 十六进制哈希


def medium(image, condition):  # 根据指定条件生成中等强度扰动
    # Preserve the earlier image-space definitions exactly.  # 保持原有图像空间扰动定义不变
    if condition == "clean":  # 判断是否为无扰动条件
        return image  # 直接返回原始图片
    if condition == "blur":  # 判断是否为模糊条件
        return image.filter(ImageFilter.GaussianBlur(max(image.size)*2.0/128))  # 按图像最长边缩放高斯模糊半径
    a = np.asarray(image)  # 将图像转换为 NumPy 像素数组
    if condition == "noise":  # 判断是否为噪声条件
        seed = int.from_bytes(hashlib.sha256(a.tobytes()).digest()[:8], "little")  # 根据像素哈希前 8 字节生成确定性随机种子
        rng = np.random.default_rng(seed)  # 初始化随机数生成器
        return Image.fromarray(np.clip(a.astype(np.float32)+rng.normal(0,20,a.shape),0,255).astype(np.uint8))  # 添加标准差为 20 的高斯噪声，截断像素范围并转回图片
    if condition == "occlusion":  # 判断是否为遮挡条件
        b=a.copy()  # 复制像素数组，避免修改原始数据
        h,w=b.shape[:2]  # 获取图像高度和宽度
        b[5*h//16:11*h//16,5*w//16:11*w//16]=127  # 将中央边长约占 37.5% 的区域设为灰色 127
        return Image.fromarray(b)  # 返回遮挡后的图片
    raise ValueError(condition)  # 遇到未知扰动类型时抛出异常


def variants(image):  # 定义扩展扰动生成器
    a = np.asarray(image)  # 读取原始像素数组
    h, w = a.shape[:2]  # 获取图像高度和宽度
    seed = int.from_bytes(hashlib.sha256(a.tobytes()).digest()[:8], "little")  # 根据图像像素生成固定随机种子
    rng = np.random.default_rng(seed)  # 初始化随机数生成器
    noise = rng.normal(0, 1, a.shape).astype(np.float32)  # 生成可供不同强度共用的标准正态噪声
    def noisy(sigma):  # 定义可调整标准差的加噪函数
        return Image.fromarray(np.clip(a.astype(np.float32) + sigma * noise, 0, 255).astype(np.uint8))  # 缩放噪声并叠加到像素，截断后转回图片
    def blurred(radius):  # 定义可调整模糊系数的函数
        return image.filter(ImageFilter.GaussianBlur(max(h, w) * radius / 128))  # 按图片尺寸计算高斯模糊半径并应用滤镜
    def occluded(fraction):  # 定义可调整中央遮挡边长比例的函数
        b = a.copy()  # 复制像素数组
        # Match old centered mask geometry, with different side lengths.  # 保持原有中央遮挡形状，仅改变边长
        lo, hi = (1 - fraction) / 2, (1 + fraction) / 2  # 计算居中遮挡区域的起止比例
        b[int(h*lo):int(h*hi), int(w*lo):int(w*hi)] = 127  # 将遮挡区域的所有像素通道设为 127
        return Image.fromarray(b)  # 返回遮挡后的图片
    yield "noise_low", noisy(10)  # 生成低强度噪声，标准差为 10
    yield "noise_high", noisy(40)  # 生成高强度噪声，标准差为 40
    yield "blur_low", blurred(1)  # 生成低强度模糊，半径系数为 1
    yield "blur_high", blurred(4)  # 生成高强度模糊，半径系数为 4
    yield "occlusion_low", occluded(0.1875)  # 生成低强度遮挡，边长比例为 18.75%
    yield "occlusion_high", occluded(0.5625)  # 生成高强度遮挡，边长比例为 56.25%
    yield "mixed", noisy(20).filter(ImageFilter.GaussianBlur(max(h,w)*2/128))  # 先添加中等噪声，再施加中等模糊
    buf = BytesIO()  # 创建内存缓冲区
    image.save(buf, "JPEG", quality=15)  # 以质量参数 15 进行 JPEG 压缩
    buf.seek(0)  # 将缓冲区读取位置移回开头
    with Image.open(buf) as jpeg:  # 从内存重新读取压缩图片
        yield "jpeg", jpeg.convert("RGB")  # 生成 RGB 格式的 JPEG 扰动图片


def hashes(image):  # 定义精确哈希与差异哈希计算函数
    im=ImageOps.exif_transpose(image).convert("RGB")  # 按 EXIF 信息校正方向并转换为 RGB
    exact=hashlib.sha256(str(im.size).encode()+im.tobytes()).digest()  # 根据图像尺寸和像素计算精确 SHA-256 哈希
    g=np.asarray(im.convert("L").resize((9,8),Image.Resampling.LANCZOS))  # 转换为灰度图并缩放至 9×8 像素
    bits=(g[:,1:]>g[:,:-1]).ravel()  # 比较水平相邻像素亮度，得到 64 个布尔值
    dh=int.from_bytes(np.packbits(bits).tobytes(),"big")  # 将比较结果打包为 64 位差异哈希整数
    return exact,dh  # 返回精确哈希和差异哈希


def duplicate_index(path):  # 定义数据集重复图片索引构建函数
    exact={}; buckets=defaultdict(list)  # 创建精确哈希字典和近似哈希分桶字典
    with ZipFile(path) as z:  # 打开数据集 ZIP 压缩包
        for i in tqdm(z.infolist(),desc="Kaggle overlap audit",unit="entry"):  # 遍历压缩包条目并显示进度
            name=PurePosixPath(i.filename).name  # 提取条目文件名
            if not re.fullmatch(r"(cat|dog)\.\d+\.jpg",name,re.I):  # 检查是否符合猫狗图片命名规则（忽略大小写）
                continue  # 跳过不符合规则的文件
            try:  # 开始处理图片读取异常
                with Image.open(BytesIO(z.read(i))) as im:  # 从 ZIP 内存数据中打开图片
                    e,h=hashes(im)  # 计算该图片的精确哈希与差异哈希
            except (OSError,ValueError):  # 捕获读取或处理图片时的指定异常
                continue  # 跳过无法处理的图片
            exact[e]=name  # 记录精确哈希对应的文件名
            for j in range(4):  # 遍历差异哈希的四个 16 位分组
                buckets[j,(h>>(16*j))&65535].append((h,name))  # 通过移位及掩码提取 16 位分组并建立候选索引
    return exact,buckets  # 返回精确哈希索引与分桶索引


def match(e,h,index):  # 定义重复或近似重复图片匹配函数
    exact,buckets=index  # 解包两种哈希索引
    if e in exact:  # 检查是否存在相同的精确哈希
        return "exact",exact[e]  # 返回精确匹配类型和文件名
    best=(4,"")  # 初始化最优距离为 4，只接受不超过 3 的匹配
    for j in range(4):  # 遍历四个 16 位哈希分组
        for q,name in buckets.get((j,(h>>(16*j))&65535),()):  # 获取对应分桶中可能匹配的候选图片
            d=(q^h).bit_count()  # 通过异或及置位计数计算汉明距离
            if d<best[0]:  # 判断当前候选距离是否更小
                best=d,name  # 更新最小距离及对应文件名
    return ("near",best[1]) if best[0]<=3 else ("","")  # 距离不超过 3 时返回近似匹配，否则返回空结果
