"""Fit preprocessing on the training fold and prepare augmented samples."""  # 模块说明：在训练折拟合预处理模型并准备增强样本
import numpy as np  # 导入 NumPy 数值计算库
from sklearn.decomposition import PCA  # 导入 PCA 主成分分析工具
from sklearn.preprocessing import StandardScaler  # 导入特征标准化工具

from image_data import CORRUPTIONS  # 导入噪声、模糊、遮挡三种主要扰动类型
from robust_model import uncertainty_shape  # 导入椭球不确定集形状矩阵计算函数


def prepare(raw,tr,va,args):  # 定义训练数据准备函数，tr 和 va 分别为训练集和验证集索引
    pca=PCA(n_components=min(args.components,len(tr)-1,raw['clean'].shape[1]),  # 设置 PCA 主成分数上限，使用随机化 SVD 并固定随机种子
            svd_solver="randomized",random_state=args.seed)
    X=pca.fit_transform(raw["clean"][tr])  # 仅在原始训练集上拟合 PCA 并执行降维
    scaler=StandardScaler().fit(X)  # 仅使用降维后的训练集拟合标准化参数
    X=scaler.transform(X)  # 对降维后的训练特征进行标准化
    def transform(z):  # 定义统一的特征转换函数
        return scaler.transform(pca.transform(z))  # 使用已拟合的 PCA 和标准化模型依次转换特征
    views={k:transform(v[va]) for k,v in raw.items()}  # 转换所有扰动条件下的验证集特征，不重新拟合
    cal=np.random.default_rng(args.seed).choice(tr,min(1500,len(tr)),replace=False)  # 从训练集中无放回随机抽取最多 1500 个校准样本
    origin=transform(raw["clean"][cal])  # 获取校准样本的原始图像转换后特征
    shifts=[transform(raw[k][cal])-origin for k in CORRUPTIONS]  # 计算各扰动条件下配对特征与原始特征的差值
    pooled=uncertainty_shape(shifts,.1)  # 汇总扰动特征差值，以 0.1 的收缩系数构造椭球形状矩阵
    order=np.random.default_rng(args.seed).permutation(len(tr))  # 使用固定随机种子打乱训练集的局部样本索引
    aug=np.empty_like(X)  # 创建与原始训练特征形状和类型相同的空矩阵
    for j,k in enumerate(CORRUPTIONS):  # 遍历三种主要扰动及其序号
        ii=order[j::len(CORRUPTIONS)]  # 通过交错切片将打乱的样本索引近似均匀分配给各扰动
        aug[ii]=transform(raw[k][tr[ii]])  # 将对应扰动的转换后特征写入增强矩阵，保持样本对齐
    return X,aug,views,pooled,pca,scaler,transform  # 返回原始及增强训练特征、验证视图、形状矩阵和预处理工具
