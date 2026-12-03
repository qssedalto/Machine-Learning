"""Frozen ResNet-18 descriptors, batched inference and reproducible feature caches."""  # 模块说明：冻结 ResNet-18 特征提取、批量推理和可复现缓存
import hashlib  # 导入哈希计算库
import os  # 导入系统工具，用于获取 CPU 核心数
from collections import deque  # 导入双端队列，用于管理待处理任务
from concurrent.futures import ThreadPoolExecutor  # 导入多线程执行工具
from time import perf_counter  # 导入高精度计时函数
import json  # 导入 JSON 序列化工具
from io import BytesIO  # 导入内存二进制缓冲区
from pathlib import Path, PurePosixPath  # 导入本地路径和 ZIP 内部路径处理工具
from tempfile import NamedTemporaryFile  # 导入临时文件创建工具
from zipfile import ZipFile  # 导入 ZIP 压缩包读取工具
import re  # 导入正则表达式库
import numpy as np  # 导入 NumPy 数组计算库
import PIL  # 导入 Pillow，用于获取版本信息
from PIL import Image, ImageOps  # 导入图像读取及方向校正工具
import torch  # 导入 PyTorch 深度学习库
import torchvision  # 导入 Torchvision 计算机视觉库
from torchvision.models import resnet18, ResNet18_Weights  # 导入 ResNet-18 模型及其预训练权重
from tqdm import tqdm  # 导入进度条工具
from image_data import CORRUPTIONS, EXTRA, medium, variants, archive_hash  # 导入图像扰动定义、生成函数和数据集哈希函数

VERSION = "resnet18-imagenet1k-v1-avgpool-512-v1"  # 定义特征提取方案的版本标识
DIM = 512  # 设置输出特征维度为 512
VIEWS = ("clean", *CORRUPTIONS)  # 定义原图及三种主要扰动条件


class Encoder:  # 定义 ResNet-18 特征提取器类
    def __init__(self, device="auto", batch_size=None, workers=None,  # 初始化设备、批大小、工作线程、预取批次及 ZIP 内存读取配置
                 prefetch_batches=4, zip_in_memory=False):
        available = torch.backends.mps.is_available()  # 检查苹果 MPS 加速是否可用
        if device == "auto":  # 判断是否启用自动设备选择
            device = "mps" if available else "cpu"  # 优先选择 MPS，否则使用 CPU
        if device == "mps" and not available:  # 检查显式指定的 MPS 是否不可用
            raise RuntimeError("MPS is unavailable; use --device cpu explicitly")  # MPS 不可用时抛出异常，提示显式使用 CPU
        self.device = torch.device(device)  # 创建 PyTorch 设备对象
        cores = os.cpu_count() or 1  # 获取 CPU 逻辑核心数，无法获取时使用 1
        self.batch_size = batch_size if batch_size is not None else (128 if device == "mps" else 32)  # 设置批大小，MPS 默认 128，其他设备默认 32
        self.workers = workers if workers is not None else min(8 if device == "mps" else 2, cores)  # 设置预处理线程数，默认 MPS 最多 8 个，其他设备最多 2 个
        self.prefetch_batches = prefetch_batches  # 保存预取批次数量
        self.zip_in_memory = zip_in_memory  # 保存是否将 ZIP 载入内存的配置
        if self.batch_size < 1 or self.workers < 1 or prefetch_batches < 1:  # 检查批大小、线程数和预取批次是否均为正数
            raise ValueError("batch size, workers and prefetch batches must be positive")  # 计算配置不合法时抛出异常
        # Avoid nested CPU thread pools during torchvision preprocessing.  # 避免 Torchvision 预处理时出现嵌套 CPU 线程池
        torch.set_num_threads(1 if device == "mps" else max(1, cores-self.workers))  # 限制 PyTorch CPU 线程数，减少线程竞争
        self.weights = ResNet18_Weights.IMAGENET1K_V1  # 选择 ImageNet-1K 预训练权重
        self.transform = self.weights.transforms()  # 获取与预训练权重匹配的图像预处理方法
        self.model = resnet18(weights=self.weights)  # 加载预训练 ResNet-18
        self.model.fc = torch.nn.Identity()  # 将最终分类层替换为恒等映射，保留 512 维特征
        self.model.eval().requires_grad_(False).to(self.device)  # 设置评估模式、冻结模型参数并移至指定设备
        # Record weight bytes and library versions, not just architecture name.  # 记录实际权重字节和软件版本，而非仅记录网络名称
        h = hashlib.sha256()  # 创建 SHA-256 哈希对象
        for k, v in self.model.state_dict().items():  # 遍历模型状态字典中的参数和缓冲区
            h.update(k.encode())  # 将参数或缓冲区名称加入哈希计算
            h.update(v.detach().cpu().contiguous().numpy().tobytes())  # 将张量转为 CPU 上的连续字节并加入哈希计算
        self.identity = dict(version=VERSION, weights_sha256=h.hexdigest(),  # 记录特征版本、权重哈希及 PyTorch、Torchvision、Pillow 版本
                             torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                             pillow=PIL.__version__)
        print(f"Frozen ResNet-18: device={self.device}, batch={self.batch_size}, "  # 输出设备、批大小、线程数、预取批次和特征维度
              f"workers={self.workers}, prefetch_batches={self.prefetch_batches}, dim={DIM}", flush=True)

    @torch.inference_mode()  # 启用推理模式，关闭梯度及相关自动求导开销
    def embed(self, tensors):  # 定义批量特征提取函数
        x = torch.stack(tensors).to(self.device)  # 将图片张量堆叠成批次并移至计算设备
        z = self.model(x).cpu().numpy().astype(np.float32, copy=False)  # 执行网络推理并将特征转为 CPU 上的 float32 NumPy 数组
        if z.shape != (len(tensors), DIM) or not np.isfinite(z).all():  # 检查特征矩阵形状及所有元素是否有限
            raise RuntimeError("Invalid CNN descriptors")  # 特征不合法时抛出异常
        return z  # 返回批量特征矩阵


def zip_records(archive):  # 定义 ZIP 图片索引构建函数
    result={}  # 创建图片索引字典
    for i in archive.infolist():  # 遍历 ZIP 压缩包条目
        name=PurePosixPath(i.filename).name.lower()  # 提取文件名并统一为小写
        m=re.fullmatch(r"(cat|dog)\.\d+\.jpg",name)  # 匹配猫狗图片命名规则
        if not m or i.is_dir():  # 检查名称是否不匹配或条目是否为目录
            continue  # 跳过无效条目
        if name in result:  # 检查图片文件名是否重复
            raise ValueError(f"Duplicate image name: {name}")  # 重复文件名时抛出异常
        result[name]=(i,-1 if m.group(1)=="cat" else 1)  # 记录 ZIP 条目信息及类别标签，猫为 -1，狗为 1
    return result  # 返回图片索引


def ordered_prefetch(fn, items, workers, limit):  # 定义有序并行预取生成器
    """Keep a bounded number of outstanding tasks; yield in input order."""  # 限制未完成任务数，并按输入顺序返回结果
    if workers == 1:  # 判断是否仅使用一个工作线程
        yield from map(fn, items)  # 单线程时顺序执行并逐项返回结果
        return  # 结束单线程处理分支
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cnn-prep") as pool:  # 创建指定工作线程数的线程池
        source = iter(items)  # 将输入数据转换为迭代器
        pending = deque()  # 创建待处理任务队列
        for item in source:  # 遍历输入数据以填充初始队列
            pending.append(pool.submit(fn, item))  # 提交预处理任务并将 Future 加入队列
            if len(pending) >= limit:  # 检查待处理任务数是否达到上限
                break  # 达到上限时停止初始任务提交
        try:  # 开始保护任务处理过程，确保退出时清理
            while pending:  # 只要队列中仍有任务就继续处理
                result = pending.popleft().result()  # 取出队首任务并等待其结果，保持输入顺序
                try:  # 尝试补充一个新的预处理任务
                    pending.append(pool.submit(fn, next(source)))  # 读取下一项数据并提交任务
                except StopIteration:  # 捕获输入迭代器耗尽异常
                    pass  # 输入耗尽时不再补充任务
                yield result  # 返回当前任务结果
        finally:  # 退出生成器时执行清理操作
            for future in pending:  # 遍历队列中剩余的任务
                future.cancel()  # 尝试取消尚未开始执行的任务


def build_cache(records, read, digest, conditions, encoder, cache_dir, tag):  # 定义特征缓存读取与构建函数
    """records are ordered (name, label) pairs; read(name) returns RGB PIL image."""  # 说明记录为有序名称标签对，读取函数返回 RGB 图片
    names=np.asarray([n for n,_ in records],dtype=str)  # 提取图片名称并转为字符串数组
    y=np.asarray([v for _,v in records],dtype=np.int8)  # 提取分类标签并转为 int8 数组
    key=hashlib.sha256(json.dumps([tag,digest,names.tolist(),y.tolist(),list(conditions),  # 根据数据集、样本顺序、标签、扰动条件及模型配置生成缓存哈希
        encoder.identity,str(encoder.device),encoder.batch_size],sort_keys=True).encode()).hexdigest()
    cache_dir.mkdir(parents=True,exist_ok=True)  # 创建缓存目录，已存在则不报错
    path=cache_dir/f"cnn-{key}.npz"  # 生成以哈希命名的 NPZ 缓存路径
    if path.exists():  # 检查缓存文件是否存在
        print(f"Loading CNN cache: {path.name}",flush=True)  # 输出正在加载缓存的提示
        with np.load(path,allow_pickle=False) as f:  # 读取 NPZ 缓存，禁止反序列化 pickle 对象
            if not np.array_equal(f["names"],names) or not np.array_equal(f["y"],y):  # 检查缓存中的图片名称和标签是否与当前数据一致
                raise RuntimeError("CNN cache alignment mismatch")  # 缓存样本对应关系不一致时抛出异常
            return {c:f[c] for c in conditions}  # 直接返回指定扰动条件下的缓存特征
    X={c:np.empty((len(names),DIM),dtype=np.float32) for c in conditions}  # 为每种扰动预分配样本数乘以 512 的 float32 特征矩阵
    tensors=[]; destinations=[]  # 创建待推理张量列表及对应存储位置列表
    workers=getattr(encoder,"workers",1)  # 读取预处理工作线程数，缺省为 1
    prefetch=getattr(encoder,"prefetch_batches",4)  # 读取预取批次数，缺省为 4
    # Budget queue by views (each normalized float32 3x224x224 tensor ~0.57 MiB).  # 按图像视图控制队列内存，每个 float32 输入张量约 0.57 MiB
    limit=max(workers, (encoder.batch_size*prefetch + len(conditions)-1)//len(conditions))  # 按批大小、预取批次和扰动条件数计算任务容量下限为线程数
    started=perf_counter()  # 记录特征提取开始时间
    infer_seconds=0.  # 初始化推理及传输累计耗时
    wait_seconds=0.  # 初始化等待预处理的累计耗时
    def prepare(item):  # 定义单张图片的预处理函数
        i,name=item  # 解包图片序号和名称
        # Torch inference mode is thread-local; no grad or graph is needed here.  # 推理模式为线程局部状态，预处理线程无需构建计算图
        with torch.inference_mode():  # 在当前预处理线程内启用推理模式
            image=read(name)  # 读取指定图片
            if any(c in EXTRA for c in conditions):  # 判断请求的条件中是否包含扩展扰动
                extras=dict(variants(image))  # 生成扩展扰动并转换为字典
            else:  # 处理无需扩展扰动的情况
                extras={}  # 创建空的扩展扰动字典
            return i, [(c,encoder.transform(extras[c] if c in EXTRA else medium(image,c)))  # 返回图片序号及各指定扰动条件对应的预处理张量
                       for c in conditions]
    def flush():  # 定义批量推理与特征写入函数
        nonlocal infer_seconds  # 允许更新外层函数的累计推理耗时
        if not tensors:  # 判断待处理张量列表是否为空
            return  # 没有待处理张量时直接返回
        t=perf_counter()  # 记录本批推理开始时间
        z=encoder.embed(tensors)  # 调用编码器进行批量特征提取
        infer_seconds+=perf_counter()-t  # 累计本批推理及传输耗时
        for (c,i),v in zip(destinations,z):  # 将每个输出特征与对应条件和样本序号配对
            X[c][i]=v  # 将特征写入指定扰动条件下的对应样本行
        tensors.clear(); destinations.clear()  # 清空已经处理的张量及存储位置列表
    iterator=ordered_prefetch(prepare,enumerate(names),workers,limit)  # 启动有序并行预处理迭代器
    with tqdm(total=len(names),desc=f"CNN {tag} ({len(conditions)} views)",unit="image") as bar:  # 创建以原始图片数量为总量的进度条
        try:  # 保护主计算过程，确保退出时关闭迭代器
            while True:  # 循环获取预处理结果
                t=perf_counter()  # 记录等待预处理结果的开始时间
                try:  # 尝试读取下一项预处理结果
                    i,prepared=next(iterator)  # 获取图片序号和各条件的预处理张量
                except StopIteration:  # 捕获迭代器耗尽异常
                    break  # 全部图片处理完毕时退出循环
                wait_seconds+=perf_counter()-t  # 累计等待预处理结果的时间
                for c,tensor in prepared:  # 遍历当前图片的各扰动条件及张量
                    tensors.append(tensor)  # 将张量加入待推理批次
                    destinations.append((c,i))  # 记录张量对应的扰动条件和图片序号
                    if len(tensors)>=encoder.batch_size:  # 判断待推理张量数是否达到批大小
                        flush()  # 达到批大小时执行推理并写入特征
                bar.update(1)  # 原始图片处理进度增加 1
                if (i+1)%200==0:  # 每处理 200 张原始图片更新性能统计
                    elapsed=max(perf_counter()-started,1e-9)  # 计算累计耗时并设置正数下限以避免除零
                    bar.set_postfix(views_s=f"{(i+1)*len(conditions)/elapsed:.1f}",  # 更新每秒处理视图数和等待预处理时间百分比
                                    wait_pct=f"{100*wait_seconds/elapsed:.0f}",refresh=False)
            flush()  # 处理最后一个未满的批次
        finally:  # 无论是否发生异常都执行清理
            iterator.close()  # 关闭预处理迭代器，触发任务清理
    elapsed=perf_counter()-started  # 计算特征提取总耗时
    print(f"CNN {tag}: {len(names)*len(conditions):,} views in {elapsed:.2f}s; "  # 输出总视图数、总耗时、处理速度、推理及等待耗时
          f"{len(names)*len(conditions)/max(elapsed,1e-9):.1f} views/s; "
          f"batch inference+transfer={infer_seconds:.2f}s; "
          f"waiting for preprocessing={wait_seconds:.2f}s",flush=True)
    if str(encoder.device)=="mps":  # 判断计算设备是否为 MPS
        for label,fn in (("allocated","current_allocated_memory"),("driver","driver_allocated_memory")):  # 遍历 MPS 张量已分配内存及驱动内存的查询函数名称
            query=getattr(torch.mps,fn,None)  # 获取对应的 MPS 内存查询函数
            if query is not None:  # 检查当前 PyTorch 是否支持该查询函数
                print(f"MPS {label} memory at extraction end: {query()/2**30:.2f} GiB",flush=True)  # 以 GiB 为单位输出特征提取结束时的内存占用
    with NamedTemporaryFile(dir=cache_dir,suffix=".npz",delete=False) as f:  # 在缓存目录中创建不会自动删除的临时 NPZ 文件
        temp=Path(f.name)  # 获取临时文件路径
    try:  # 保护缓存写入操作，确保结束后清理临时文件
        np.savez(temp,names=names,y=y,**X)  # 将样本名称、标签和全部特征矩阵写入临时 NPZ 文件
        temp.replace(path)  # 用写入完成的临时文件替换正式缓存文件
    finally:  # 无论缓存写入是否成功均执行清理
        temp.unlink(missing_ok=True)  # 删除残留临时文件，不存在时忽略
    print(f"Saved CNN cache: {path.name}",flush=True)  # 输出特征缓存保存成功的提示
    return X  # 返回各扰动条件对应的特征矩阵


def kaggle_views(path,encoder,cache_dir,conditions,selected=None,per_class=0,seed=42):  # 定义 Kaggle 特征提取入口，支持指定样本或按类别抽样
    digest=archive_hash(path)  # 计算数据集 ZIP 文件的 SHA-256 哈希
    source=path  # 默认直接从磁盘路径读取 ZIP
    if getattr(encoder,"zip_in_memory",False):  # 判断是否启用 ZIP 全量内存读取
        print(f"Reading ZIP into RAM: {path.stat().st_size/2**30:.2f} GiB",flush=True)  # 输出即将载入内存的 ZIP 文件大小（GiB）
        source=BytesIO(path.read_bytes())  # 将 ZIP 文件全部读取至内存缓冲区
    with ZipFile(source) as z:  # 打开磁盘或内存中的 ZIP 压缩包
        lookup=zip_records(z)  # 建立图片名称、ZIP 条目和类别标签索引
        names=np.asarray(sorted(lookup))  # 按文件名排序以固定样本顺序
        if selected is not None:  # 判断是否提供了指定样本名单
            names=np.asarray(selected,dtype=str)  # 使用指定名单及其原有顺序
        elif per_class:  # 否则判断是否需要按类别抽样
            rng=np.random.default_rng(seed)  # 使用指定种子初始化随机数生成器
            names=np.sort(np.concatenate([rng.choice([n for n in names if lookup[n][1]==y],  # 分别从猫狗类别无放回抽取指定数量样本，再合并排序
                               per_class,replace=False) for y in (-1,1)]))
        records=[(n,lookup[n][1]) for n in names]  # 构建有序的图片名称与类别标签记录
        def read(name):  # 定义从 ZIP 读取单张图片的内部函数
            with Image.open(BytesIO(z.read(lookup[name][0]))) as im:  # 将指定 ZIP 条目的字节读入内存并打开图片
                return ImageOps.exif_transpose(im).convert("RGB")  # 校正 EXIF 方向并将图片转换为 RGB
        # Fail explicitly on corrupt image, rather than silently changing paired samples.  # 损坏图片应明确报错，避免静默破坏配对样本
        raw=build_cache(records,read,digest,conditions,encoder,cache_dir,"Kaggle")  # 调用缓存构建函数获取全部指定条件的深度特征
    return raw,np.asarray([v for _,v in records]),names,digest  # 返回特征字典、类别标签、图片名称及数据集哈希
