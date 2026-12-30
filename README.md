# 以发音为参照的文本引导多尺度时序融合与情感预测

**Speech-referenced multiscale fusion for multimodal sentiment analysis**

一句话里的重音能提示模型关注哪一刻的表情。如果再根据口型调整声画配对，情感预测会更准吗？我们用同一句话的多种时间排列，分别检验配对正确率、错配造成的干扰和正确配对带来的增益。

[实验与代码说明](docs/timing.md) · [40 份汇总数据](results/timing/) · [核验脚本](tools/verify_timing.py) · [可运行示例](examples/timing_demo.py)

## 最新结果

测试集包含 CMU-MOSI 的 686 句和 CMU-MOSEI 的 4,659 句。下表是完整测试集的平均绝对误差（MAE），越低越好。两种模型分开分析。

| 模型和条件 | CMU-MOSI | CMU-MOSEI |
|---|---:|---:|
| 完整配对 | 0.586270 | 0.471249 |
| 同一模型，仅关闭口型更新 | 0.586202 | 0.471350 |
| 顺序加权变体 | 0.587300 | 0.471166 |
| 同一变体，匹配与公共分数修正一起关闭 | 0.587337 | 0.471438 |

在完整配对模型中，仅关闭口型更新后，两库 MAE 的变化方向不同，校正区间都包含零。顺序加权变体在 MOSEI 非零评分句上对错配敏感，不能把这一结果直接解释为启用口型匹配的独立收益。

### 配对分数为什么能这么高？

![语音移动与视觉选择分布](figures/timing/origin_zh.png)

每行对应一种语音起点，金框表示正确画面。左侧探针在第一行答对 93.85%，但 4,537 句话里有 4,534 句在三个起点下始终选择同一列。三行等权计分后，正确率只有 33.33%。右侧探针训练时见过三个起点，平均为 33.56%。这些百分比衡量配对选择。

### 怎么复核

在仓库根目录运行前两条命令只需 Python 3.9 或更高版本，后面使用 NumPy 和 SciPy。测试神经网络模块还需 PyTorch。

~~~bash
python tools/verify_timing.py
python examples/grid_proof.py
python -m pip install -r requirements.txt
python examples/timing_demo.py
python -m unittest discover -s tests -v
~~~

- [三起点检验与九格分解](msa/timing.py) 提供探针、按来源计算区间和相对时序分量的读出。
- [六种配对与双尺度融合](msa/assignment.py) 使用时间先验、唇音匹配分数和表情响应。
- [顺序加权变体](msa/order_weighting.py) 给出逐词门控和冻结参数下的对照条件。
- [复算范围与数据字典](results/timing/README.md) 区分真实汇总值、合成示例和依赖授权输入的步骤。

公开版包含研究代码、汇总数据和重绘脚本。所有公开示例使用合成输入。原始音视频、逐句标注和预测、可识别特征、训练权重及本机私有配置均不在这次发布中。标准测试集曾参与探索，后续统计仍以已训练的模型为条件。

## 历史研究记录

以下预稿和早期实验使用不同的局部表征、初始化数量与对照条件。请根据相应的数据表复核，避免把不同版本合并成一次实验。

[早期中文预稿](docs/manuscript-zh.pdf) · [早期方法与对照](docs/method.md) · [数据与复现范围](docs/data.md) · [历史汇总表](results/controls/scores.csv)

### 词内对应关系的早期检验

[保持视觉和语音不变时，口型提供了什么？](docs/correspondence.md) · [实现](msa/evidence.py) · [汇总表](results/correspondence/)

口型通道可帮助区分三种人工位置关系，但同一套输入用于情感预测时没有显示稳定的独立增益。这组分析与下方预稿使用不同的局部表示，分开报告。它还给出三位置下两种常见干预等价的推导和数值检查。

### 早期预稿对应实验

固定上游编码器和三个预测分量，用直接回归估计情感强度。在完全相同的权重上分别移除局部时序、联合移动口型和表情、保留同位置声学权重。下表为测试集全句平均绝对误差，越低越好。

| 条件 | CMU-MOSI | CMU-MOSEI |
|---|---:|---:|
| 真实配对 | 0.586576 | 0.471279 |
| 关闭局部时序 | 0.587006 | 0.471323 |
| 双向联合错配 | 0.587500 | 0.471295 |
| 同位置声学加权 | 0.586650 | 0.471207 |
| 真实配对，三档强度对照 | 0.590370 | 0.470647 |

![直接回归下真实配对相对五项对照的平均误差降幅及视频级同时区间](figures/timing_effects.png)

MOSI 包含 686 句、31 个视频，MOSEI 包含 4,659 句、676 个视频。每库使用三个冻结主干种子，每个种子三次配对初始化。64 组词内扰动按句汇总。误差区间按视频整簇重抽 20,000 次，在两个库的 34 项主要比较内同时校正。真实配对相对关闭与错配的平均改善很小，区间均含零。口型相对同位置声学加权的变化方向在两个库上相反。

这是在既有测试来源上的探索性研究。我们保留不利对照，不据此宣称已解决精确情感延迟或稳定超过所有基线。每个数字可在 [summary.csv](results/controls/summary.csv) 与 [paired.csv](results/controls/paired.csv) 中定位，使用直接回归的条件名为 LD。

### 历史结果的核验

Python 3.9 及以上。已有 NumPy、SciPy 的环境可直接运行后两条命令。完整神经网络测试还使用 PyTorch，本机实验使用 2.7.0。

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tools/check_tables.py
~~~

- [词内对齐](msa/alignment.py) 实现保留语音对比长度的变换与有向尺度差。
- [预测头](msa/heads.py) 提供词级文本门控、直接预测分量与中性质量分量。
- [强度回归](msa/direct.py) 用视频折外摘要拟合两路绝对强度和增减系数。
- [评价](msa/metrics.py) 提供视频重抽、配对误差与事后理想选择下界。
- [测试](tests/test_core.py) 使用固定随机数生成的数组验证代数性质、形状、泄漏防护与梯度。

公开包包含研究核心代码、文稿与聚合结果。受限语料、可识别面部、逐句真值、逐视频标识及训练权重留在本地。表格核验能检查已发布数值的内部一致性，不能代替从授权原始语料重训。

## English summary

We study whether lip matching improves multimodal sentiment predictions when speech already weights facial expressions. The current release contains aggregate tables, temporal probes, local fusion operators and offline examples. The synthetic examples do not estimate benchmark performance. Corpus access and upstream training are separate. See the [protocol](docs/timing.md) and [data guide](results/timing/README.md).
