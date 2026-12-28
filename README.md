# 以发音为参照的文本引导多尺度时序融合与情感预测

**Speech-referenced multiscale fusion for multimodal sentiment analysis**

本项目研究文本、语音和视觉的词内时序交互。我们的核心问题是，已知声音在何处突出后，显式唇音匹配还能否帮助模型读到对情感预测有用的表情变化？

[中文研究预稿](docs/manuscript-zh.pdf) · [方法和对照](docs/method.md) · [数据与复现范围](docs/data.md) · [完整汇总表](results/controls/scores.csv)

## 新增的对应关系检验

[保持视觉和语音不变时，口型提供了什么？](docs/correspondence.md) · [实现](msa/evidence.py) · [汇总表](results/correspondence/)

口型通道可帮助区分三种人工位置关系，但同一套输入用于情感预测时没有显示稳定的独立增益。新分析与下方预稿使用不同的局部表示，分开报告。它还给出三位置下两种常见干预等价的推导和数值检查。

## 预稿对应实验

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

## 本地检查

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

We study whether speech-referenced visual timing adds predictive information beyond acoustic weighting. The release contains a portable implementation of the local representation and readouts, controlled comparisons on CMU-MOSI and CMU-MOSEI, and aggregate checks. The current estimates do not establish a consistent incremental benefit of lip direction across video sources. Raw recordings, subject-level outputs, model checkpoints and private machine configuration are excluded.
