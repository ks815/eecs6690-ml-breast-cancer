# 论文复现指导报告：基于支持向量机与特征选择的乳腺癌诊断

## I. 目标与方法概述 (Introduction and Goal Overview)

本项目的目标是复现 Mehmet Fatih Akay 提出的**结合特征选择的支持向量机（SVM）**模型，该模型用于乳腺癌诊断。该研究旨在利用 SVM 结合特征选择的方法诊断乳腺癌，并在 breast-cancer-wisconsin.data 上进行实验 。该方法取得了非常可观的结果，最高分类准确率达到了 99.51%。

该方法的核心逻辑是：

1. 使用 F-score 技术对训练集上的每个特征的重要性进行排序。

2. 利用 **网格搜索（Grid Search）** 结合 10 折交叉验证 (CV) 来优化 RBF 核函数的惩罚参数 C 和核函数参数 c。

## II. 数据集准备 (Dataset Preparation)

1. 数据源与特征

• 数据集： breast-cancer-wisconsin.data。

• 样本数量： 683 个样本 （在总共699个样本的基础上删去了16个有缺失值?的样本）。

• 类别分布： 444 个样本属于良性（Benign）类别，其余样本属于恶性（Malignant）类别。

• 特征 (Features)： 包含 9 个特征，每个特征值是 1 到 10 之间的整数。

    ◦ F1: Clump thickness

    ◦ F2: Uniformity of cell size 

    ◦ F3: Uniformity of cell shape 

    ◦ F4: Marginal adhesion

    ◦ F5: Single epithelial cell size

    ◦ F6: Bare nucleoi 

    ◦ F7: Bland chromatin 

    ◦ F8: Normal nuclei 

    ◦ F9: Mitoses 

2. 数据划分

实验在 breast-cancer-wisconsin.data 的不同训练集-测试集划分比例上进行。需重复以下三种划分并进行实验：

1. 50%-50% 划分 (训练集:测试集) 

2. 70%-30% 划分 (训练集:测试集) 

3. 80%-20% 划分 (训练集:测试集) （最高准确率 99.51% 在此划分下取得）

## III. 算法逻辑和模块细节 (Algorithm Logic and Module Details)

整个模型基于Fig_1.png 所示的框图（SVM-based model using grid search to optimize model parameters and F-score calculation to select input features）。

1. 特征选择模块 (Feature Selection using F-score)

特征选择是构建分类系统的重要问题，它有利于建立具有良好预测性且计算密集度较低的模型。

• 方法： 使用 F-score 技术来衡量两组实数之间的区分度。F-score 越大，该特征的区分度越有可能更高。

• 计算： 在训练集上计算每个特征 i 的 F-score 值 F_i。 $F_i$ 的定义如下（其中 $\bar{x}_i,\ \bar{x}_i^{(+)},\ \bar{x}_i^{(-)}$ 分别是整个、正类、负类数据集上第 $i$ 个特征的平均值）：

$$
F_i =
\frac{\big(\bar{x}_i^{(+)}-\bar{x}_i\big)^2+\big(\bar{x}_i^{(-)}-\bar{x}_i\big)^2}
{\frac{1}{n_{+}-1}\sum_{k=1}^{n_{+}}\big(x_{k,i}^{(+)}-\bar{x}_i^{(+)}\big)^2
+\frac{1}{n_{-}-1}\sum_{k=1}^{n_{-}}\big(x_{k,i}^{(-)}-\bar{x}_i^{(-)}\big)^2}
$$

• 特征排序与子集构建：

    1. 计算 F-score 并按降序排列。（F-score在不同比例训练集和测试集划分下计算得到的值见 Fig_5.png）

    2. 根据 F-score 的相对重要性，乳腺肿瘤相关特征的程度从高到低依次是 F6, F3, F2, F1, F7, F8, F5, F4, F9。

    3. 构建九个模型（#1 到 #9），每个模型依次包含 F-score 排名最高的 N 个特征，其中 N=1,2,dots,9。

        ▪ 例如，模型 #5 包含 F6, F3, F2, F1, F7 共五个特征。

2. SVM 模型与参数优化 (SVM Model and Parameter Optimization)

• 模型与核函数： 使用支持向量机 (SVM) 进行分类。选择最常用的 **径向基函数（RBF）** 作为核函数。

    ◦ RBF 核函数：$K(x_i,x_j)=\exp\{-c\lVert x_i - x_j\rVert^2\}$。

• 待优化参数： 惩罚参数 C 和核函数参数 $\gamma$。

• 优化方法： 对于中等规模的问题，**网格搜索（Grid Search）** 是一种有效寻找最佳 C 和 $\gamma$ 的方法。

    ◦ 步骤： 对搜索空间中的每一对 (C,$\gamma$)，在训练集上进行 k-fold 交叉验证 (CV)。该研究使用 10 折 CV 。

    ◦ 网格搜索空间定义：

$$
\log_2 C \in \{-5,-4,\dots,15\}
$$

$$
\log_2 \gamma \in \{-15,-11,\dots,3\}
$$

    ◦ 选择最佳参数： 选择产生最高总体 CV 分类率的 (C,$\gamma$) 参数对。

3. 总体复现步骤 (Step-by-Step Replication Guide)

你必须对三种数据划分比例（50-50%, 70-30%, 80-20%）的每一种，重复执行以下步骤，共进行九次模型迭代（N=1到9）：

1. 数据划分： 载入 breast-cancer-wisconsin.data 数据集，并按指定的比例划分为训练集和测试集 。

2. F-score 计算与排序： 在训练集上计算所有 9 个特征的 F-score。

3. 模型迭代 (N=1 to 9)： a. 生成特征子集： 选择 F-score 最高的 N 个特征，形成当前的训练子集。 b. 参数优化 (Grid Search)： 在该训练子集上执行 10 fold Cross Validation 网格搜索，确定最优的 (C,$\gamma$) 值。 c. 模型训练： 使用最优 (C,$\gamma$) 值和选定的 N 个特征训练 SVM 预测模型。 d. 模型评估： 使用该模型对测试集进行预测，并记录性能指标（分类准确率、混淆矩阵等）。

4. 结果记录： 记录 Fig_2.png 所示的所有模型在不同划分下的分类准确率，并重点记录 Model #5 的所有性能指标。

## IV. 性能评估指标 (Performance Evaluation Measures)

性能评估指标包括分类准确率、敏感度、特异度、阳性和阴性预测值、ROC 曲线和混淆矩阵。

1. 混淆矩阵 (Confusion Matrix)

混淆矩阵记录了实际和预测的分类信息：

**Confusion matrix representation**

| Actual \ Predicted | Positive              | Negative              |
|--------------------|-----------------------|-----------------------|
| **Positive**       | True positive (TP)    | False negative (FN)   |
| **Negative**       | False positive (FP)   | True negative (TN)    |

2. 关键指标计算

$$\text{Classification accuracy (\%)}=\frac{TP+TN}{TP+FP+FN+TN}\times100$$

$$\text{Sensitivity (\%)}=\frac{TP}{TP+FN}\times100$$

$$\text{Specificity (\%)}=\frac{TN}{FP+TN}\times100$$

$$\text{Positive predictive value (\%)}=\frac{TP}{TP+FP}\times100$$

$$\text{Negative predictive value (\%)}=\frac{TN}{FN+TN}\times100$$

ROC 曲线： 基于真阳性率和假阳性率，用于评估分类器性能，曲线下的面积越大，分类器性能越好。

## V. 预期复现结果 (Expected Replication Outcomes)

复现应聚焦于取得最高准确率的 Model #5（包含 F6, F3, F2, F1, F7 共五个特征）。

Model #5 在不同比例训练集和测试集划分下的评估结果见 Fig_3.png。

Model #5 在不同比例训练集和测试集划分下的混淆矩阵见 Fig_4.png。

（注：从 Fig_4.png 可见，假阳性（FP）和假阴性（FN）的数量随着训练集大小的增加而减少。）

--------------------------------------------------------------------------------

复现总结：
通过 F-score 选择特征并结合 SVM 模型，该方法在乳腺癌诊断任务中取得了有希望的结果。 需确保特征选择的顺序（F6, F3, F2, F1, F7...）和网格搜索的参数空间设置准确无误，这是成功复现 99.51% 准确率的关键 [6, 13]。