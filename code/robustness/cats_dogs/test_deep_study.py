"""Optional CNN tests; no network access or pretrained weight download."""  # 模块说明：无需联网或下载预训练权重的可选 CNN 单元测试
import unittest  # 导入 Python 单元测试框架
try:  # 尝试导入可选 CNN 依赖
    import torch  # 导入 PyTorch
    import torchvision  # 导入 Torchvision
except ImportError:  # 捕获依赖缺失导致的导入异常
    torch=None  # 标记 CNN 依赖不可用

@unittest.skipIf(torch is None,"Optional CNN dependencies absent")  # CNN 依赖缺失时跳过整个测试类
class DeepTests(unittest.TestCase):  # 定义 CNN 实验相关的单元测试类
    def test_medium_deterministic(self):  # 测试主要图像扰动的定义及确定性
        import numpy as np  # 导入 NumPy 数值计算库
        from PIL import Image, ImageFilter  # 导入图片构造及高斯模糊工具
        from image_data import medium, CORRUPTIONS, variants, EXTRA  # 导入主要和扩展图像扰动函数及条件常量
        a=np.random.default_rng(42).integers(0,256,(31,45,3),dtype=np.uint8)  # 以固定种子生成 31×45 的随机 RGB 像素数组
        im=Image.fromarray(a)  # 将随机像素数组转换为 PIL 图片
        np.testing.assert_array_equal(np.asarray(medium(im,"clean")),a)  # 断言无扰动条件返回与原图完全一致的像素
        np.testing.assert_array_equal(np.asarray(medium(im,"blur")),  # 断言中等模糊与直接使用原定高斯模糊参数的结果一致
            np.asarray(im.filter(ImageFilter.GaussianBlur(max(im.size)*2.0/128))))
        expected=a.copy()  # 复制原始数组作为预期遮挡结果
        h,w=a.shape[:2]  # 获取图像高度及宽度
        expected[5*h//16:11*h//16,5*w//16:11*w//16]=127  # 将中央指定区域设置为灰色 127
        np.testing.assert_array_equal(np.asarray(medium(im,"occlusion")),expected)  # 断言遮挡函数输出与预期像素完全一致
        for k in CORRUPTIONS:  # 遍历三种主要扰动类型
            np.testing.assert_array_equal(np.asarray(medium(im,k)),np.asarray(medium(im,k)))  # 断言同一图片重复执行相同扰动时输出一致
        self.assertEqual(tuple(k for k,_ in variants(im)),EXTRA)  # 断言扩展扰动生成顺序和名称与 EXTRA 定义完全一致

    def test_cache_batch_alignment(self):  # 测试批量特征写入的样本对齐及缓存复用
        import tempfile  # 导入临时目录工具
        from pathlib import Path  # 导入路径处理工具
        import numpy as np  # 导入 NumPy 数值计算库
        from PIL import Image  # 导入 PIL 图片构造工具
        from deep_features import build_cache,DIM  # 导入特征缓存构建函数及特征维度常量
        class Fake:  # 定义模拟编码器，无需加载真实 CNN 权重
            identity={"test":True}  # 设置模拟编码器的标识信息
            device="cpu"  # 指定模拟计算设备为 CPU
            batch_size=3  # 设置批大小为 3，用于测试非整批处理
            workers=2  # 设置两个预处理工作线程
            prefetch_batches=2  # 设置预取批次数为 2
            def transform(self,im):  # 定义模拟图像预处理方法
                return np.asarray(im).mean()  # 以图片的像素均值模拟预处理结果
            def embed(self,values):  # 定义模拟批量特征提取方法
                return np.tile(np.asarray(values,dtype=np.float32)[:,None],(1,DIM))  # 将每个输入值复制为 DIM 维 float32 特征向量
        records=[("a",-1),("b",1)]  # 构造两张模拟图片及其猫狗标签
        def read(n):return Image.new("RGB",(10,10),(10,10,10) if n=="a" else (20,20,20))  # 根据图片名称构造像素值分别为 10 或 20 的纯色 RGB 图片
        with tempfile.TemporaryDirectory() as tmp:  # 创建自动清理的临时缓存目录
            args=(records,read,"digest",("clean","blur"),Fake(),Path(tmp),"test")  # 构造缓存函数参数，包含原图和模糊两种条件
            x=build_cache(*args)  # 首次构建特征缓存
            np.testing.assert_array_equal(x["clean"][:,0],[10,20])  # 断言原图特征第一列与样本顺序正确对应
            y=build_cache(*args)  # 再次调用缓存函数，读取已保存特征
            np.testing.assert_array_equal(x["blur"],y["blur"])  # 断言两次获得的模糊特征完全一致
    def test_ordered_prefetch(self):  # 测试并行预取的输出顺序及异常传播
        from deep_features import ordered_prefetch  # 导入有序并行预取函数
        self.assertEqual(list(ordered_prefetch(lambda i:i*i,range(19),4,5)),  # 断言四线程计算 19 个平方数时仍保持原输入顺序
                         [i*i for i in range(19)])
        def fail(i):  # 定义用于模拟工作线程异常的函数
            if i==3:  # 判断当前任务输入是否为 3
                raise ValueError("worker failed")  # 在指定任务中主动抛出异常
            return i  # 其他任务直接返回输入值
        with self.assertRaisesRegex(ValueError,"worker failed"):  # 断言工作线程中的 ValueError 能传播至调用方且消息匹配
            list(ordered_prefetch(fail,range(10),2,4))  # 执行并消费预取生成器以触发模拟异常
    def test_latest_preparation(self):  # 测试训练数据准备函数的维度及训练集预处理一致性
        from types import SimpleNamespace  # 导入轻量参数对象类型
        import numpy as np  # 导入 NumPy 数值计算库
        from training_data import prepare  # 导入训练数据准备函数
        from image_data import CORRUPTIONS  # 导入主要图像扰动类型常量
        rng=np.random.default_rng(42)  # 创建固定种子的随机数生成器
        X=rng.normal(size=(20,8))  # 生成 20 个样本、8 维特征的模拟原始矩阵
        raw={"clean":X, **{k:X+rng.normal(size=X.shape)*.1 for k in CORRUPTIONS}}  # 构造原图及叠加独立小幅高斯噪声的模拟扰动特征
        tr=np.arange(15); va=np.arange(15,20)  # 指定前 15 个样本为训练集，后 5 个为验证集
        p=prepare(raw,tr,va,SimpleNamespace(components=4,seed=42))  # 调用预处理函数，指定 4 个 PCA 主成分及随机种子
        clean,aug,views,A,pca,scaler,transform=p  # 解包原始及增强训练特征、验证视图、形状矩阵与预处理工具
        self.assertEqual(clean.shape,(15,4))  # 断言原始训练特征维度为 15×4
        self.assertEqual(aug.shape,(15,4))  # 断言增强训练特征维度为 15×4
        self.assertEqual(A.shape,(4,4))  # 断言椭球形状矩阵维度为 4×4
        np.testing.assert_allclose(pca.mean_,X[tr].mean(axis=0))  # 断言 PCA 均值等于原始训练集均值，检查拟合数据范围
        np.testing.assert_allclose(views["clean"],transform(X[va]))  # 断言原图验证特征与使用已拟合转换函数的结果一致
        self.assertEqual(set(views),set(raw))  # 断言验证视图的条件集合与输入特征条件集合一致
