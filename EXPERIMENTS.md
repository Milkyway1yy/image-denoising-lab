# 实验记录

## 固定协议

- 训练：360张原图，40×40 patch，batch=8，200轮，共9000步。
- 优化：Adam，初始学习率0.001，第120、160轮乘0.5。
- 配对：固定/混合模型同初始化、同干净patch、同标准噪声；独立优化器。
- 混合噪声：σ∈[0,50)，不是[0,55]。
- BN重估：仅训练数据，batch=32，200批，累积平均，无梯度更新。
- 最终评价：40张验证图和68张BSD68，8个σ，6种方法。
- 统计：逐图PSNR平均，再在三个训练种子间计算均值和样本SD。

## 证据

[汇总JSON](results/replication/aggregate_metrics.json) · [汇总CSV](results/replication/aggregate_metrics.csv) · [完整核验记录](results/replication/completion_audit.json)

逐图记录：[2026](results/replication/seed_2026/evaluation/per_image.csv) · [2027](results/replication/seed_2027/evaluation/per_image.csv) · [2028](results/replication/seed_2028/evaluation/per_image.csv)

![Validation](results/replication/training_validation_curves.png)

## 定性结果

预先固定种子2027、BSD68按文件名排序第一张图、中心96×96区域；未按效果挑图。

![sigma25](results/replication/seed_2027/evaluation/bsd68_example_sigma25.png)

σ=5时，固定25模型会损失本可保留的纹理；混合模型较好地保留结构，但BN重估的帮助并不一致。

![sigma5](results/replication/seed_2027/evaluation/bsd68_example_sigma5.png)

## 整理边界

结果、数据清单和历史审计字段未改写。记录中可能出现旧路径与旧源文件哈希，它们属于实验溯源，不是当前入口名称。原始公开代码可在提交 `cef5ed278d152ef3084d813fd5adfbed4b7c1a15` 中查阅。

当前精简代码可运行新的实验；新运行目录与历史结果分离。由于入口和日志结构已整理，不承诺新入口与历史运行逐位一致，也不允许用旧权重直接恢复为新训练。公开核验只核对数值记录；完整权重和图像数组检查在本地历史工程中完成。

## 数据

下载脚本保留作者仓库URL和文件校验值。原始图片不随代码重新分发，第三方数据的使用条件不由代码MIT许可代替。
