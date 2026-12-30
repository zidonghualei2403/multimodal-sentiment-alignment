# 声画配对与情感预测

[中文概览](../README.md) · [Aggregate results](../results/timing/) · [English figure](../figures/timing/probes_en.png)

## 1　先检验模型在选什么

保持文本不变。语音起点和视觉起点分别取 0、1、2，按模三循环移动，得到九种组合。对每个语音起点，探针从三列视觉候选中选一列。正确选项在主对角线上。并列最高分时均分 1 分。

- 固定起点探针只用开发集第 0 行训练。在测试时先看同一探针的第 0 行，再看三行平均。
- 多起点探针用全部三行训练。
- 位移探针先对相同相对位移的内部表示取平均。它的选择随两路共同移动而循环变化，这一性质由构造保证。

![七个模型配置的起点对照](../figures/timing/probes_zh.png)

两个数据集包含两类架构的七种配置。W 使用按词对齐的特征，I 使用相对序号，A、B 为具有时间戳的两个配置。左侧在输入端移位，右侧在声画融合路径移位。固定探针的降幅按百分点计，区间按 70 项比较校正。检验使用同一套分组，六个融合层区间和四个输入层区间的下限高于零。

### 换一段画面

在三个观测点中，把离自身均值最近的那个位置叫作锚点。对同一个 MulT-A 固定探针，只在两条声画交互路径上用另一视频的特征替换视觉输入，保持原始视觉锚点位置不变。其他路径仍保留原始输入。

| 视觉条件 | 固定语音起点 | 起点等权 | 三行选择不变的句数 |
|---|---:|---:|---:|
| 原画面 | 93.85% | 33.33% | 4,534 |
| 保留锚点的替换画面 | 93.98% | 33.33% | 4,532 |

原始起点上的换前减换后为 −0.132 个百分点，按 337 组视频对和七项比较校正的区间约为 [−0.815, +0.551]。这一检验没有穷尽所有位置线索。换用位移探针时，对应的原始与替换得分为 36.90% 和 38.15%，不是表内的同一分类器。见 [逐探针核对](../results/timing/probes/same_batch.csv) 和 [补充比较](../results/timing/probes/same_secondary.csv)。

## 2　再检验配对怎样影响预测

给定同一句话的九个预测值 `F[i,j]` 和人工评分 `y`，令相对位移 `d=(j-i)%3`，位置和 `s=(i+j)%3`。主效应是行、列均值与总体均值之差。K 和 H 分别按 d 和 s 分组计算同样的偏差。去掉 K 会保留 H。

- 错配代价 B 是六格非对角平均绝对误差减三格对角平均绝对误差。
- R 是从原预测分数中去掉 K[0] 之后的绝对误差增量。
- R_lip 只把 K[0] 换成在同样的模型权重下，仅按语音给表情加权时计算的相对位移分量。

在绝对误差下，如果九个原始分数以及调整后的第十个分数都落在人工评分同一侧，B 恰好等于 R 的 1.5 倍。这时不能把两项检验一致视为两次独立验证。[精确分数示例](../examples/grid_proof.py) 包含同侧、跨侧和加性反例。

| 数据集 | 合格句数 | 每句模型数 × 抽样数 | 严格同侧的记录数 | 占比 |
|---|---:|---:|---:|---:|
| MOSI | 665 | 18 × 64 | 751,670 / 766,080 | 98.12% |
| MOSEI | 4,292 | 18 × 64 | 4,770,373 / 4,944,384 | 96.48% |

同一视频中的句子与同一句子的多次预测并不独立。统计区间以视频或配对视频组为重抽样单位。表中占比只描述公式的适用范围。

## 3　区分两套系统

[完整配对](../msa/assignment.py) 为六种排列计算时间权重和加入口型后的权重。对每个词，将语音加权的原始表情响应加上两种权重之差所产生的调整。短窗和长窗共享三个中心，长窗不可用时沿用短窗。关闭更新仍保留画面与语音。

[顺序加权](../msa/order_weighting.py) 沿用以声学加权训练的预测层。模型先求各词的六种排列特征，用句级系数控制偏离均值的程度，再用词级门控改变非锚点的混合比例。`mean0` 取六个门控后特征的均值。历史 `off` 对照同时去掉显式口型匹配和共享分数修正。对该变体没有单独报告保留修正时只关闭匹配的强度差。

![顺序加权模型的对照结果](../figures/timing/order_zh.png)

每格为对照减原配对的 MAE 乘以 1,000。正值表示原配对的误差更小。非零组按取整前的人工评分划分。全体 MOSEI 的双路径错配代价为 0.000227。非零组为 0.000532，零分组为 −0.000854，按句数加权恢复总体值。没有把分组方向不同解释为已通过组间交互检验。

## 4　代码入口

| 文件 | 输入与输出 |
|---|---|
| [timing.py](../msa/timing.py) | 探针接收形如 [N,3,3,D] 的特征，行是语音，列是画面。任务检验用 [N,3,3] 的预测和 [N] 评分。对每个模型和方向先计算误差后取平均。 |
| [assignment.py](../msa/assignment.py) | 词级短、长窗的时间矩阵和匹配矩阵分别为 [N,3,3]，声学权重为 [N,3]，表情和声学预测均为 [N,3,7]。原始槽位编号固定，短窗与长窗的七维响应合成 28 维输入。 |
| [order_weighting.py](../msa/order_weighting.py) | 每词提供时间矩阵 D、匹配矩阵 C、语音权重 v、表情 Y、声学预测 A、七维运动尺度 motion，以及已拟合的 temperature 与 boost。词级得分使用 276 维归一化向量与系数。缺长窗时传 None。 |
| [timing_demo.py](../examples/timing_demo.py) | 使用固定随机种子的合成数据检查探针、视觉替换、时间先验、局部响应与三个预测分支。小型示例函数代替原始网络，输出与 synthetic_reference.json 逐项核对。 |
| [plot_timing.py](../tools/plot_timing.py) | 使用 Matplotlib 从公开 CSV 重绘图表。英文运行 `python tools/plot_timing.py`，中文加参数 `zh`，本机需有中文字体。 |

授权数据和上游特征须另行准备。以上公开程序覆盖核心算子与输出分析，未提供原始媒体到所有训练权重的一键流程。详细评分口径见[数据字典](../results/timing/README.md)。

## English reading guide

The first comparison scores one fixed probe under one versus three speech origins. The next comparison substitutes visual inputs on the two audiovisual paths, holding the raw visual anchor fixed. The final analysis measures prediction error under temporal interventions. Matching accuracy and sentiment regression use different targets.

Use `msa.timing.task` with an absolute rating and a grid of predictions. Its optional alternative grid keeps acoustic weighting of facial expression. The reported identity is conditional on all nine predictions and the adjusted score. It is not a predictive success rate. The two model families have distinct off conditions. See the data guide for the recorded contrasts.
