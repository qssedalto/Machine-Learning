"""CNN features with linear, ellipsoid and augmentation COPT classifiers."""  # 模块说明：基于 CNN 特征比较线性 SVM、椭球鲁棒 SVM 及数据增强模型
import argparse  # 导入命令行参数解析工具
import json  # 导入 JSON 序列化工具
from pathlib import Path  # 导入文件路径处理工具
import cvxpy as cp  # 导入 CVXPY，用于检查优化求解器
import numpy as np  # 导入 NumPy 数值计算库
from sklearn.model_selection import StratifiedKFold, train_test_split  # 导入分层交叉验证及训练测试集划分工具
from sklearn.metrics import roc_auc_score  # 导入 ROC 曲线下面积计算函数
from tqdm import tqdm  # 导入进度条工具
from deep_features import Encoder, kaggle_views, VIEWS  # 导入 CNN 编码器、Kaggle 特征提取函数及主要视图
from image_data import CORRUPTIONS, EXTRA  # 导入主要扰动和扩展扰动类型
from training_data import prepare  # 导入训练集预处理及增强函数
from robust_model import solve, critical_radius  # 导入鲁棒 SVM 求解和临界半径计算函数
from evaluation import metrics, write_csv, accuracy, bootstrap_means, sign, save_plot, plt  # 导入评价指标、结果保存、配对 Bootstrap 及绘图工具

FAMILIES=("CNN SVM","CNN ellipsoid","CNN augmented","CNN augmented ellipsoid")  # 定义四种对比模型：普通 SVM、椭球鲁棒、增强及增强椭球鲁棒
PAIRS=((FAMILIES[1],FAMILIES[0]),(FAMILIES[2],FAMILIES[0]),(FAMILIES[3],FAMILIES[2]))  # 定义三组模型与基线的配对比较关系


def configs(args):  # 定义超参数组合生成器
    for C in args.C:  # 遍历候选惩罚系数 C
        yield FAMILIES[0],C,0.  # 生成普通 SVM 配置，鲁棒半径比例为零
        yield FAMILIES[2],C,0.  # 生成数据增强 SVM 配置，鲁棒半径比例为零
        for a in args.alpha:  # 遍历候选鲁棒半径比例 alpha
            yield FAMILIES[1],C,a  # 生成椭球鲁棒 SVM 配置
            yield FAMILIES[3],C,a  # 生成数据增强结合椭球鲁棒 SVM 的配置


def fit(cfg,prep,y,solver):  # 定义指定模型及超参数的训练函数
    family,C,alpha=cfg  # 解包模型名称、惩罚系数和半径比例
    X,aug,_,A,*_=prep  # 从预处理结果中提取原始特征、增强特征和椭球形状矩阵
    if "augmented" in family:  # 判断模型是否采用数据增强
        X=np.concatenate([X,aug])  # 沿样本方向拼接原始与增强训练特征
        y=np.tile(y,2)  # 复制标签，使增强样本与原始样本标签对应
    A=A if alpha else None  # 半径比例为零时不使用椭球形状矩阵
    crit=critical_radius(X,y,A)  # 计算当前训练数据和形状矩阵对应的理论临界半径
    w,b,info=solve(X,y,C,alpha*crit,solver,A)  # 以 alpha 乘临界半径作为实际鲁棒半径，求解 SVM
    return w,b,dict(info,critical_radius=crit,rho=alpha*crit)  # 返回权重、偏置及包含临界半径和实际半径的求解信息


def evaluate(scores,y,names,out,seed=42,bootstrap=2000):  # 定义测试集评价与结果输出函数，默认 Bootstrap 重复 2000 次
    result=[];overall=[];predictions=[];correct={}  # 初始化逐条件指标、汇总指标、预测记录和正确性数组
    for family,views in scores.items():  # 遍历各模型及其分类得分
        acc={}  # 创建当前模型的平衡准确率字典
        for k,s in views.items():  # 遍历当前模型的各图像扰动条件
            pred=sign(s)  # 将分类得分转换为正负类别标签
            m=metrics(y,pred)  # 计算真实标签与预测标签对应的分类指标
            acc[k]=m["balanced_accuracy"]  # 记录当前条件下的平衡准确率
            correct[family,k]=pred==y  # 记录各图片是否被正确分类，用于配对比较
            result.append(dict(model=family,condition=k,**m,roc_auc=float(roc_auc_score(y,s))))  # 保存当前模型和扰动条件的分类指标及 ROC AUC
            predictions.extend(dict(model=family,condition=k,image=n,actual=int(a),prediction=int(b),score=float(v))  # 逐张图片记录模型、扰动、真实标签、预测标签及分类得分
                for n,a,b,v in zip(names,y,pred,s))
        overall.append(dict(model=family,clean=acc["clean"],  # 汇总原图准确率、主要扰动均值、扩展扰动均值及最差条件准确率
            medium_mean=float(np.mean([acc[k] for k in CORRUPTIONS])),
            extra_mean=float(np.mean([acc[k] for k in EXTRA])),
            worst_condition=min(acc.values())))
    pairs=[]  # 初始化模型配对比较结果列表
    for family,baseline in PAIRS:  # 遍历预先定义的模型与基线组合
        for group,keys in (("clean",("clean",)),("medium",CORRUPTIONS),("extra",EXTRA)):  # 分别比较原图、主要扰动组和扩展扰动组
            delta=np.mean([correct[family,k].astype(float)-correct[baseline,k].astype(float) for k in keys],axis=0)  # 计算每张图片跨指定条件平均后的两个模型正确性差异
            lo,hi=bootstrap_means(delta,y,bootstrap,seed)  # 通过分层配对 Bootstrap 计算差异的置信区间
            point=np.mean([delta[y==c].mean() for c in (-1,1)])  # 计算两类别差异均值的等权平均作为点估计
            pairs.append(dict(model=family,baseline=baseline,group=group,difference=float(point),ci_low=lo,ci_high=hi))  # 记录模型配对、条件组、平衡准确率差异及置信区间
    for name,rows in (("overall",overall),("image_robustness",result),("predictions",predictions),("paired_aggregate",pairs)):  # 遍历四类需要保存的实验结果表格
        write_csv(out/(name+".csv"),rows)  # 将对应结果写入 CSV 文件
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)  # 创建比较柱状图及坐标轴
    for j,k in enumerate(("clean","medium_mean","extra_mean","worst_condition")):  # 遍历四项模型汇总评价指标
        ax.bar(np.arange(len(overall))+(j-1.5)*.18,[r[k] for r in overall],.18,label=k)  # 绘制不同模型各项指标的分组柱状图
    ax.set(xticks=range(len(overall)),xticklabels=[r["model"] for r in overall],ylabel="Balanced accuracy",ylim=(0,1))  # 设置模型名称、平衡准确率轴标签及纵轴范围
    ax.tick_params(axis="x",labelrotation=15);ax.legend()  # 旋转横轴标签并显示图例
    save_plot(fig,out,"comparison")  # 保存模型比较图为 PNG 和 PDF
    print(json.dumps(overall,indent=2))  # 以格式化 JSON 输出汇总评价结果


def main():  # 定义实验主程序入口
    base=Path(__file__).resolve().parent  # 获取当前脚本所在目录
    p=argparse.ArgumentParser(description=__doc__)  # 创建命令行参数解析器
    p.add_argument("--kaggle-zip",type=Path,required=True)  # 设置必需的 Kaggle 数据集 ZIP 路径
    p.add_argument("--output",type=Path)  # 设置可选实验结果输出路径
    p.add_argument("--cache-dir",type=Path,default=base/"data"/"feature_cache")  # 设置特征缓存目录及默认位置
    p.add_argument("--device",choices=["auto","mps","cpu"],default="auto")  # 设置计算设备选项，默认自动选择
    p.add_argument("--batch-size",type=int,default=None,help="MPS default 128; CPU default 32")  # 设置可选推理批大小，缺省由编码器决定
    p.add_argument("--workers",type=int,default=None,help="Parallel image preparation workers")  # 设置可选图像预处理线程数
    p.add_argument("--prefetch-batches",type=int,default=4,help="Bounded queue depth in batches")  # 设置预取队列批次数，默认 4
    p.add_argument("--zip-in-memory",action="store_true",help="Keep compressed Kaggle archive in RAM")  # 设置是否将整个 ZIP 文件载入内存
    p.add_argument("--per-class",type=int,default=0)  # 设置每类抽样数量，零表示使用全部样本
    p.add_argument("--seed",type=int,default=42)  # 设置随机种子，默认 42
    p.add_argument("--folds",type=int,default=5)  # 设置分层交叉验证折数，默认 5
    p.add_argument("--components",type=int,default=80)  # 设置 PCA 主成分数量上限，默认 80
    p.add_argument("--C",type=float,nargs="+",default=[1,10,100])  # 设置 SVM 惩罚系数 C 的候选值
    p.add_argument("--alpha",type=float,nargs="+",default=[.025,.1,.25])  # 设置鲁棒半径相对临界半径的候选比例
    p.add_argument("--clean-tolerance",type=float,default=.02)  # 设置相对基线允许的原图平衡准确率下降幅度，默认 2 个百分点
    p.add_argument("--solver",choices=["COPT","CLARABEL"],default="COPT")  # 设置优化求解器，默认 COPT，可选 CLARABEL
    args=p.parse_args()  # 解析命令行传入的参数
    if (args.per_class<0 or args.folds<2 or args.components<1 or args.seed<0 or (args.batch_size is not None and args.batch_size<1)  # 检查抽样数、折数、主成分、种子、批大小、容差及超参数取值是否合法
        or not 0<=args.clean_tolerance<=1 or any(not np.isfinite(c) or c<=0 for c in args.C)
        or any(not 0<a<1 for a in args.alpha)):
        p.error("Invalid parameters")  # 参数不合法时终止程序并报告错误
    if args.solver not in cp.installed_solvers():  # 检查所选求解器是否已安装
        p.error(f"{args.solver} unavailable")  # 求解器不可用时终止程序
    out=args.output or base/"results"/f"deep_{args.solver.lower()}_{args.per_class or 'all'}_seed{args.seed}"  # 确定结果目录，默认按求解器、样本规模及种子命名
    if out.exists() and any(out.iterdir()):  # 检查输出目录是否已存在且非空
        p.error(f"Output exists: {out}; choose --output")  # 拒绝覆盖已有实验结果，提示指定新目录
    out.mkdir(parents=True,exist_ok=True)  # 创建实验输出目录
    encoder=Encoder(args.device,args.batch_size,args.workers,args.prefetch_batches,args.zip_in_memory)  # 根据命令行配置初始化冻结的 CNN 特征提取器
    raw,y,names,digest=kaggle_views(args.kaggle_zip,encoder,args.cache_dir,VIEWS,  # 提取或加载 Kaggle 原图和主要扰动的特征、标签、名称及数据集哈希
                                  per_class=args.per_class,seed=args.seed)
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=args.seed)  # 按类别分层随机划分 80% 训练集和 20% 测试集
    if min(np.sum(y[tr]==-1),np.sum(y[tr]==1))<args.folds:  # 检查训练集中每个类别的样本数是否足以进行交叉验证
        p.error("Too few samples for folds")  # 样本数量不足时报告错误并退出
    write_csv(out/"split.csv",[dict(image=names[i],label=int(y[i]),split=s)  # 保存训练与测试样本名称、标签及所属集合，便于复现实验
        for s,ii in (("train",tr),("test",te)) for i in ii])
    jobs=list(dict.fromkeys(configs(args)));rows=[]  # 生成并去重超参数组合，同时初始化验证结果列表
    cv=StratifiedKFold(args.folds,shuffle=True,random_state=args.seed)  # 创建固定种子的分层 K 折交叉验证器
    for fold,(a,b) in enumerate(cv.split(tr,y[tr]),1):  # 遍历训练集内部各折的训练和验证索引
        prep=prepare(raw,tr[a],tr[b],args)  # 仅使用当前训练折拟合预处理及估计不确定集，并转换验证折
        for cfg in tqdm(jobs,desc=f"Fold {fold}/{args.folds}",unit="solve"):  # 遍历所有候选模型配置并显示求解进度
            w,bias,info=fit(cfg,prep,y[tr[a]],args.solver)  # 使用当前训练折拟合候选 SVM
            scores={k:v@w+bias for k,v in prep[2].items()}  # 计算各验证条件下的线性分类得分
            acc={k:accuracy(y[tr[b]],s) for k,s in scores.items()}  # 计算各验证条件的平衡准确率
            rows.append(dict(fold=fold,model=cfg[0],C=cfg[1],alpha=cfg[2],**acc,  # 记录当前折的模型配置、指标、退化状态及求解时间
                degenerate=bool(info["degenerate"] or len(np.unique(sign(scores["clean"])))<2),
                seconds=info["seconds"]))
        write_csv(out/"validation_folds.csv",rows)  # 每完成一折就保存累计验证结果
    summaries=[]  # 初始化交叉验证汇总列表
    for cfg in jobs:  # 遍历候选模型配置
        rr=[r for r in rows if (r["model"],r["C"],r["alpha"])==cfg]  # 筛选当前配置在所有交叉验证折中的记录
        acc={k:float(np.mean([r[k] for r in rr])) for k in VIEWS}  # 计算各扰动条件下跨折平均平衡准确率
        summaries.append(dict(model=cfg[0],C=cfg[1],alpha=cfg[2],**acc,  # 汇总配置指标、主要扰动平均及最差准确率，并检查所有折是否非退化
            medium_mean=float(np.mean([acc[k] for k in CORRUPTIONS])),
            worst_medium=min(acc[k] for k in CORRUPTIONS),valid=not any(r["degenerate"] for r in rr)))
    write_csv(out/"validation_summary.csv",summaries)  # 保存交叉验证汇总结果
    chosen={}  # 初始化各模型最终选择的超参数字典
    for family in FAMILIES:  # 按预定顺序遍历四种模型，先选择普通 SVM 基线
        pool=[r for r in summaries if r["model"]==family and r["valid"]]  # 筛选当前模型中未退化的候选配置
        if not pool:  # 检查是否存在有效候选配置
            raise RuntimeError(f"No nondegenerate candidate: {family}")  # 无非退化候选时终止实验
        if family==FAMILIES[0]:  # 判断当前模型是否为普通 SVM 基线
            eligible=pool  # 基线的全部有效候选均可参与选择
            key=lambda r:(r["clean"],r["medium_mean"])  # 优先最大化原图准确率，再比较主要扰动平均准确率
        else:  # 处理其余三种模型的超参数选择
            eligible=[r for r in pool if r["clean"]>=chosen[FAMILIES[0]]["clean"]-args.clean_tolerance]  # 筛选原图准确率不低于基线减去允许容差的配置
            key=lambda r:(r["worst_medium"],r["medium_mean"],r["clean"])  # 优先最大化最差主要扰动准确率，再比较平均及原图准确率
        chosen[family]=dict(max(eligible or pool,key=key),clean_constraint_met=bool(eligible))  # 选择最优合格配置；无合格配置时回退到有效候选并记录约束未满足
    (out/"selected.json").write_text(json.dumps(chosen,indent=2))  # 将选中的各模型超参数保存为 JSON
    prep=prepare(raw,tr,te,args)  # 使用完整训练集重新拟合预处理并转换独立测试集
    _,_,views,_,pca,scaler,transform=prep  # 提取测试视图及已拟合的 PCA、标准化器和转换函数
    weights=[];biases=[];infos={}  # 初始化最终模型权重、偏置及求解信息容器
    for family,r in chosen.items():  # 遍历各模型已选定的超参数
        w,b,info=fit((family,r["C"],r["alpha"]),prep,y[tr],args.solver)  # 使用完整训练集训练最终模型
        weights.append(w);biases.append(b);infos[family]=info  # 保存各最终模型的参数及求解信息
    np.savez(out/"frozen_models.npz",names=np.asarray(list(chosen)),weights=np.stack(weights),  # 将冻结模型参数、预处理参数、编码器标识及训练数据集哈希保存为 NPZ
        biases=np.asarray(biases),pca_mean=pca.mean_,components=pca.components_,
        scaler_mean=scaler.mean_,scaler_scale=scaler.scale_,
        encoder_identity=np.asarray(json.dumps(encoder.identity,sort_keys=True)),
        source_sha256=np.asarray(digest))
    (out/"metadata.json").write_text(json.dumps(dict(source_sha256=digest,seed=args.seed,  # 保存实验来源、随机种子、折数、求解器、样本量、探索性标记及计算配置
        folds=args.folds,solver=args.solver,encoder=encoder.identity,device=str(encoder.device),
        n_train=len(tr),n_test=len(te),exploratory=True,models=infos,
        batch_size=encoder.batch_size,workers=encoder.workers,prefetch_batches=encoder.prefetch_batches),indent=2))
    extra,ey,en,ed=kaggle_views(args.kaggle_zip,encoder,args.cache_dir,EXTRA,selected=names[te])  # 仅对测试集指定样本提取扩展扰动特征
    if ed!=digest or not np.array_equal(ey,y[te]) or not np.array_equal(en,names[te]):  # 核对扩展特征的数据集哈希、标签及样本顺序
        raise RuntimeError("Extra feature alignment mismatch")  # 发现扩展特征与测试样本不一致时抛出异常
    views.update({k:transform(v) for k,v in extra.items()})  # 使用已拟合的预处理模型转换扩展扰动并加入测试视图
    scores={family:{k:v@w+b for k,v in views.items()} for family,w,b in zip(chosen,weights,biases)}  # 计算四种冻结模型在所有测试条件下的分类得分
    evaluate(scores,y[te],names[te],out,args.seed)  # 评价测试结果并输出指标、配对区间及图表
    print(f"Results: {out.resolve()}")  # 输出实验结果目录的绝对路径


if __name__=="__main__":  # 判断当前文件是否作为脚本直接执行
    main()  # 运行实验主程序
