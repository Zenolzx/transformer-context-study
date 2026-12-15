# Transformer 下一词元预测中上下文长度的边际收益及其训练演化规律

本仓库提供大样本配对实验的统计复算数据。研究使用 [TinyStories V2](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main) 英文故事与自行训练的 Transformer。实验 A 固定一个模型，B 分解同一批预测，C 用另外 64 个模型和新故事复核。

## 怎样核对论文

|论文位置|数据与核对方法|
|---|---|
|表 1、2|[抽样审计](records/audit.json)、[正式设计](records/frozen.json)、[训练过程](records/training.csv)。预实验 40 个阶段，正式实验 321 个阶段|
|表 3、图 1|[首选预测](data/A-pred.npz)、[逐长度指标](results/metrics.csv)、[翻倍增益](results/adjacent.csv)|
|表 4|[adjacent.csv](results/adjacent.csv) 的 diff 行为后一次减前一次|
|表 5|[实验 A 题目](data/A.csv) 的 target 与 A-pred.npz 第 4、128 词元输入下首选 ID 比较。各列命中取 1，未命中取 0。按 00、01、10、11 排列得到 99399、23290、7032、51279|
|表 6、图 2|[阶段均值](results/stages.csv)、[64 条轨迹](results/seeds.csv)|
|表 7、8|[主结果和敏感性复核](results/summary.json) 中 C_mean、C_ci、removed、story_ci、cross_ci 等。C 数组依次为末期增益和早晚增益差|
|附录|[预实验结果](records/pilot-summary.json)、[预算公式](scripts/budget.py)、[逐题数据](data/)、[模型配置](records/config.json)|

表中比例换算为百分数或百分点时乘以 100，先计算再取整。counts 和 ID 不做换算。[两条例句](results/examples.csv) 的 row_id 从 0 开始。

## 在 CPU 上复算

在仓库根目录执行。测试环境使用 NumPy 2.4.4、SciPy 1.18.1。建议使用与原环境一致的 Python 版本，见 requirements.txt。

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/recompute.py
```

脚本先检查 SHA256SUMS，再核对正式实验 1,926 个正确率和 A 的平均置信度，重做 20,000 次按开头簇重抽、10,000 次双向重抽及预实验预算。两行 PASS 表示结果通过。生成的表位于 recomputed/，保留 results/ 供对照。运行无需显卡、模型权重或访问原始故事。

## 文件说明与边界

- data/pilot.csv、A.csv、C.csv 按原清单顺序保存。row_id 从 0 开始。offset、end 是公开训练文件中的字节范围，右端不含。t 是故事内从 0 开始的目标位置。target 为原文词元 ID，length 为故事词元数，cluster 为开头八词哈希排序后的组号，match 表示整篇是否与训练材料存在连续 12 词匹配。组号仅在本批有效。
- data/A-pred.npz 保留原始三列，依次为预测 ID、首选概率、真实词元负对数损失。按字符串 4、8、16、32、64、128 取数组。行序对应 A.csv。
- 60001–60008 是预实验，62001–62064 是 C。每个种子一个 NPZ。hits 轴依次是训练步数 100 至 500（间隔 100）、上述六个前文长度、按题目顺序打包的位。使用 numpy.unpackbits(hits, axis=-1, count=题目数) 解码，1 表示命中。C 与预实验不含逐题概率，无法复算这两批的平均置信度及损失。
- records/training.csv 提供阶段、累计训练词元、验证损失、计时和原始权重及预测哈希。原始哈希与压缩后的文件哈希用途不同。records/frozen.json 中原清单哈希对应未精简的本地文件，公开版文件以 SHA256SUMS 为准。
- 此包支持从评估记录复算统计结论。没有分发原故事正文、模型权重、完整训练环境或未公开的历史排除清单，无法只靠本仓库从头重建训练与抽样。原始数据可从上方链接查阅。提交时间为整理发布的时间，不能据此证明事前注册。
