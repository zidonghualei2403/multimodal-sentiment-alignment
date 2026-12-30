# 汇总数据与评价口径

这些表来自已经完成的实验。数据只保留按数据集、条件、种子或评分等级汇总的统计量。与旧版 [controls](../controls/) 和 [correspondence](../correspondence/) 使用不同的模型配置。请在各自的条件内比较。

[实验说明](../../docs/timing.md) · [表格核验](../../tools/verify_timing.py) · [文件摘要](SHA256SUMS)

## 目录

| 目录 | 核心文件 | 对应问题 |
|---|---|---|
| [probes](probes/) | native_summary、native_confusion、native_probes | 同一探针是否随语音起点改变选择？ |
| [probes](probes/) | same_batch、same_secondary、same_cohort、switch_matrix | 保留锚点、仅在声画交互路径替换画面时，配对正确率与逐句选择怎样变化？ |
| [pairing](pairing/) | replicate_metrics、own_fits、geometry_equivalence | 完整配对的逐模型汇总和九格绝对误差恒等式。 |
| [pairing](pairing/) | title_metrics、title_intervals、retrain_primary、own_paired | 固定权重和重新训练的对照。title 表保存的是全体测试句的冻结模块检查，own_paired 还区分有效子集和抽样块。 |
| [pairing](pairing/) | all_baselines、calibration、ucmr_mosi、ucmr_mosei | 与统一输入的外部融合模块比较。适配结果不能当成原作者端到端训练的成绩。 |
| [pairing](pairing/) | seven_grade、intensity_by_label | 按取整后的等级汇总的混淆计数、召回率与分数组均值。 |
| [order](order/) | fits、metrics、pairs | 顺序加权变体及参照模型。354 行逐次拟合汇总、34 行系统汇总、40 项配对区间。 |
| [checks](checks/) | crema_position、ordered_task、ordered_intervals 等 | 独立演员材料上的时间间距与连续平移检查。 |
| [checks](checks/) | source400、common_effects、transfer_intervals | 开发集探索，包括同一视频内的异句替换和公共修正，不能与测试集估计合并。 |

## 关键字段

- MAE 越小越好。相关系数 Corr、二分类准确率 Acc-2、加权 F1 和七分类准确率 Acc-7 越大越好。二分类排除人工评分恰好为零的句子。Acc-7 对人工与预测分数截断至 [−3,3]，取最近整数，正中间取偶数。分类指标按百分数报告。
- probes 中的 path 只有 input 和 branch 两个取值，分别表示输入端和融合路径。ranker 为 fixed、balanced、relative 时分别是固定起点、多起点和按相对位移打分的探针。native_confusion 的 fraction 是 0 到 1 的行内比例。shortcut_gap 为固定起点正确率减同一探针的轮换平均正确率。
- pairing 中 392 对应完整配对，377 对应早期三档强度模型。full_true 为完整配对，full_audio 为同一模型只关口型更新。trained_audio 代表另行训练。三者不可互换。随机方向主分析使用 random64 和合并后的两批初始化，cohort 为 both。七分类表中的 denom 为该等级句数乘 18 和 64。
- order 中 chosen 为预先固定的顺序加权版本，off 同时关闭匹配与共享修正，both 同时改变特征和门控，gate 仅改变门控，anchor 固定锚点并交换其余两列。old 将顺序系数置为 1，noguard 取消词级门控，mean0 使用六种门控后特征的均值。same_size 按同幅度比较两个修正方向，仅为配对诊断，没有独立预测器的指标行。P 为三档强度参照，DPDF3_scale 为统一校准的三头 DPDF-LQ。
- 对照 MAE 减去原模型 MAE 为正，表示原模型误差更小。CSV 中使用原始差值。部分图片中为方便阅读乘了 1,000。lo、hi 或 lower、upper 为区间端点，se 为按独立来源重抽样得到的标准误，family 为同一校正组的比较数。不同探针、条件和抽样口径请按其各自的比较组解释。
- 主要顺序加权比较按视频重抽样 20,000 次，以标准误和 40 项 Bonferroni 校正构造区间。不同初始化使用同一批视频。重新训练的 12 个比较使用联合自助抽样的最大统计量。历史指标代码中的默认校正并非每一张新表的校正办法。

## 怎样核验

在仓库根目录运行 `python tools/verify_timing.py`。脚本用标准库读取汇总值，核对 SHA-256、探针降幅、逐次拟合均值、七分类计数、两种误差口径和区间计算。清单对 CSV 按 LF 行尾计算摘要。

这些检查验证已公开的汇总数之间能否相互还原。区间检查使用已存标准误，不重新抽取未公开的逐视频记录。若有自己的授权预测，请传入按来源汇总的损失与计数，调用 `msa.timing.paired_interval_from_totals`。原始数据、逐句标签、逐视频标识、语音和人脸特征、私人记录以及权重均不随表格分发。

## English summary

Each row is an aggregate. In the pairing analysis, full_audio disables only the lip update in the trained model. In the order-weighted analysis, off removes both the matching step and the common score correction. Positive error differences favor the original pairing. Nonzero uses the continuous rating before rounding. The controls on development data are exploratory.

The offline verifier checks recorded aggregates, including standard errors and denominators. Recomputing the video bootstrap from raw inputs requires independently authorized source data. The bundled synthetic examples are separate from the empirical CSV files.
