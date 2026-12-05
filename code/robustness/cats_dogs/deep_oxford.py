"""Apply frozen CNN SVMs to previously observed Oxford images, without refitting."""  # 模块说明：在此前已观察过的 Oxford 图片上评价冻结模型，不重新拟合
import argparse  # 导入命令行参数解析工具
import hashlib  # 导入哈希计算库
import json  # 导入 JSON 序列化及解析工具
from pathlib import Path  # 导入文件路径处理工具
import numpy as np  # 导入 NumPy 数值计算库
from PIL import Image,ImageOps  # 导入图片读取与 EXIF 方向校正工具
from tqdm import tqdm  # 导入进度条工具
from deep_features import Encoder,build_cache,VIEWS  # 导入冻结 CNN 编码器、特征缓存函数及主要视图
from image_data import EXTRA,duplicate_index,hashes,match,archive_hash  # 导入扩展扰动、重复图片索引、哈希匹配及文件哈希工具
from evaluation import write_csv  # 导入 CSV 结果保存函数
from deep_study import evaluate  # 复用主实验程序的模型评价函数


def main():  # 定义 Oxford 跨数据集评价主程序
    base=Path(__file__).resolve().parent  # 获取脚本所在目录
    p=argparse.ArgumentParser(description=__doc__)  # 创建命令行参数解析器
    p.add_argument("--models",type=Path,required=True)  # 设置必需的冻结模型 NPZ 文件路径
    p.add_argument("--kaggle-zip",type=Path,required=True)  # 设置必需的 Kaggle 训练来源 ZIP 路径，用于校验和去重
    p.add_argument("--oxford-root",type=Path,required=True)  # 设置必需的 Oxford 数据集根目录
    p.add_argument("--output",type=Path,required=True)  # 设置必需的评价结果输出目录
    p.add_argument("--cache-dir",type=Path,default=base/"data"/"feature_cache")  # 设置特征缓存目录及默认位置
    p.add_argument("--device",choices=["auto","mps","cpu"],default="auto")  # 设置计算设备，默认自动选择 MPS 或 CPU
    p.add_argument("--batch-size",type=int,default=None,help="MPS default 128; CPU default 32")  # 设置可选的批量推理大小
    p.add_argument("--workers",type=int,default=None,help="Parallel image preparation workers")  # 设置可选图像预处理线程数
    p.add_argument("--prefetch-batches",type=int,default=4,help="Bounded queue depth in batches")  # 设置预取队列批次数，默认 4
    args=p.parse_args()  # 解析命令行参数
    if args.output.exists() and any(args.output.iterdir()):  # 检查输出目录是否已存在且非空
        p.error("Output exists")  # 拒绝覆盖已有评价结果
    with np.load(args.models,allow_pickle=False) as f:  # 以禁止 pickle 反序列化的方式读取冻结模型文件
        model={k:f[k] for k in f.files}  # 将 NPZ 文件中全部数组载入模型字典
    if str(model["source_sha256"])!=archive_hash(args.kaggle_zip):  # 校验 Kaggle ZIP 哈希是否与冻结模型记录的来源一致
        p.error("Kaggle archive mismatch")  # 训练来源数据集不一致时终止程序
    encoder=Encoder(args.device,args.batch_size,args.workers,args.prefetch_batches)  # 按指定计算配置初始化 CNN 编码器
    if json.loads(str(model["encoder_identity"]))!=encoder.identity:  # 核对编码器权重哈希及软件版本是否与训练时一致
        p.error("Encoder versions or weights mismatch; reproduce training environment")  # 编码器标识不一致时终止，要求复现训练环境
    root=args.oxford_root  # 取得 Oxford 数据集根目录
    text=(root/"annotations"/"list.txt").read_text()  # 读取 Oxford-IIIT Pet 数据集标注文件
    records={}  # 初始化图片名称与分类标签字典
    for line in text.splitlines():  # 逐行解析标注文本
        if not line.strip() or line.lstrip().startswith("#"):  # 判断是否为空行或以井号开头的注释行
            continue  # 跳过空行及注释行
        name,_,species,_=line.split()  # 提取图片名称和物种编号，忽略品种类别及品种编号
        if species not in ("1","2") or Path(name).name!=name:  # 检查物种编号合法性及图片名称是否为单独文件名
            raise ValueError("Invalid Oxford annotation")  # 遇到非法标注时抛出异常
        records[name]=-1 if species=="1" else 1  # 将 Oxford 物种编号转换为猫 -1、狗 1 的标签
    index=duplicate_index(args.kaggle_zip)  # 构建 Kaggle 图片的精确及近似哈希索引
    retained=[];audit=[]  # 初始化保留样本列表和排除审计记录
    digest=hashlib.sha256(text.encode())  # 以标注文本初始化数据集 SHA-256 哈希对象
    for name,label in tqdm(sorted(records.items()),desc="Oxford overlap audit",unit="image"):  # 按名称排序遍历 Oxford 图片并显示重复检查进度
        path=root/"images"/(name+".jpg")  # 构造当前图片的文件路径
        try:  # 开始处理图片读取及哈希计算异常
            digest.update(path.read_bytes())  # 将当前图片文件字节加入数据集哈希
            with Image.open(path) as im:  # 打开当前 Oxford 图片
                e,h=hashes(im)  # 计算解码图片的精确哈希和差异哈希
        except (OSError,ValueError,Image.DecompressionBombError):  # 捕获文件读取、无效图片及解压炸弹异常
            audit.append(dict(image=name,status="unreadable",kaggle_match=""))  # 记录不可读取的图片及排除原因
            continue  # 跳过无法处理的图片
        kind,other=match(e,h,index)  # 在 Kaggle 哈希索引中查找精确或近似匹配
        if kind:  # 判断是否找到重复或近似重复图片
            audit.append(dict(image=name,status=kind,kaggle_match=other))  # 记录匹配类型及对应 Kaggle 图片名称
        else:  # 处理未发现匹配的图片
            retained.append((name,label))  # 将未匹配的图片及标签加入评价样本
    y=np.asarray([v for _,v in retained])  # 从保留样本中提取真实分类标签数组
    names=np.asarray([n for n,_ in retained])  # 从保留样本中提取图片名称数组
    if set(y)!={-1,1}:  # 检查保留样本是否同时包含猫和狗两个类别
        raise RuntimeError("Both classes required")  # 缺少任一类别时抛出异常
    def read(name):  # 定义 Oxford 单张图片读取函数
        with Image.open(root/"images"/(name+".jpg")) as im:  # 打开指定名称的 Oxford 图片
            return ImageOps.exif_transpose(im).convert("RGB")  # 校正 EXIF 方向并转换为 RGB
    raw=build_cache(retained,read,digest.hexdigest(),(*VIEWS,*EXTRA),encoder,args.cache_dir,"Oxford")  # 提取或加载保留样本在全部主要及扩展条件下的 CNN 特征
    scores={}  # 初始化各冻结模型的分类得分字典
    for family,w,b in zip(model["names"].tolist(),model["weights"],model["biases"]):  # 依次读取已保存的模型名称、权重向量及偏置
        scores[family]={k:(((v-model["pca_mean"])@model["components"].T-model["scaler_mean"])  # 使用冻结的 PCA 和标准化参数转换各视图，再计算线性 SVM 得分，不重新拟合
                    /model["scaler_scale"])@w+b for k,v in raw.items()}
    args.output.mkdir(parents=True,exist_ok=True)  # 创建评价结果输出目录
    if audit:  # 判断是否存在被排除的图片记录
        write_csv(args.output/"excluded.csv",audit)  # 将排除审计结果保存为 CSV 文件
    else:  # 处理没有任何排除样本的情况
        (args.output/"excluded.csv").write_text("image,status,kaggle_match\n")  # 创建仅含表头的排除审计 CSV 文件
    (args.output/"metadata.json").write_text(json.dumps(dict(dataset="Oxford-IIIT Pet",  # 保存 Oxford 样本统计、编码器配置、去重规则、模型哈希及探索性评价标记
        n_annotated=len(records),n_evaluated=len(y),cats=int(np.sum(y==-1)),dogs=int(np.sum(y==1)),
        excluded=len(audit),encoder=encoder.identity,device=str(encoder.device),
        batch_size=encoder.batch_size,workers=encoder.workers,prefetch_batches=encoder.prefetch_batches,
        duplicate_rule="decoded SHA256 or dHash Hamming <=3",
        frozen_model_sha256=archive_hash(args.models),refitted=False,
        exploratory=True,previously_observed=True),indent=2))
    evaluate(scores,y,names,args.output)  # 复用主实验评价函数输出跨数据集分类指标、配对区间和图表


if __name__=="__main__":  # 判断当前文件是否作为脚本直接执行
    main()  # 运行 Oxford 跨数据集评价主程序
