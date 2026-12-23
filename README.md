# GRPO 与可验证的算术奖励

在 4 GB 显存下，用小型预训练语言模型比较不同后训练方法的算术表现。

同一套 **80 道单数字算术题、3 个训练种子**上，有序预热、监督续训和混合 GRPO 的单模型平均准确率分别为 **84.17%、85.42% 和 84.58%**。混合 GRPO 的三模型集成答对 **73/80 题**。

[演示文稿](ppt/grpo-arithmetic.pptx)　[原版与首轮](docs/baseline.md)　[逐次记录](benchmarks/v2/runs.csv)　[结果汇总](benchmarks/v2/summary.csv)　[依赖来源](sources.md)

## 结果图与实验示例

![有序预热、监督续训、混合 GRPO 的单模型与集成表现](docs/images/accuracy-and-ensemble.png)

单模型准确率按三个种子取平均。混合 GRPO 的三模型中位数集成答对 73/80 题，每题需要运行三个模型。

![留出算式的正确值、预热与两个续训分支的实际输出](docs/images/held-out-question-examples.png)

种子 42，按两种续训的答对组合分组举例。个别组只有一题，整体准确率以全部留出题为准。

![两种续训的 KL 偏移和裁剪前梯度范数](docs/images/training-diagnostics.png)

两种分支各续训 80 步，每 10 步分组，再对三个种子取平均。KL 的参照为有序预热后策略。

[查看 13 页 PPT](ppt/grpo-arithmetic.pptx)。以上图片分别取自第 9、11、13 页。

## 方法

采用 Transformers 和 PEFT，参照 TRL 实现限定答案范围的训练循环。在交叉熵之外，惩罚九个数字分界点上的累计概率误差。LoRA 秩增至 16，覆盖隔层的 15 个注意力层。两条分支各续训 80 步，混合分支同时保留监督信号。

训练与评测沿用原题目划分。LoRA 调整 Q、V 投影，累计分布损失权重 0.8。每题采样 16 次，混合分支监督项权重 0.4、KL 系数 0.08。单模型成绩按三个种子的准确率平均，集成按逐题答案中位数计算。

## 第二轮实测

三个种子重复评测同一套 80 道题，答案限定为单个数字。

| 训练方法 | 种子 42 | 种子 43 | 种子 44 | 平均准确率 |
| --- | ---: | ---: | ---: | ---: |
| 首轮分阶段 GRPO | 16 | 9 | 15 | 16.67% |
| 有序监督预热 | 72 | 69 | 61 | 84.17% |
| 继续监督训练 | 74 | 69 | 62 | 85.42% |
| 混合 GRPO | 73 | 69 | 61 | 84.58% |

### 三个模型的预测取中位数后答对 73 题

对每道题分别取三个种子的预测中位数，推理需要运行三个模型。

| 训练分支 | 单模型平均准确率 | 中位数答对题数 | 集成准确率 |
| --- | ---: | ---: | ---: |
| 有序监督预热 | 84.17% | 71 / 80 | 88.75% |
| 继续监督训练 | 85.42% | 69 / 80 | 86.25% |
| 混合 GRPO | 84.58% | 73 / 80 | 91.25% |

单模型优先考虑监督续训。混合 GRPO 的集成结果来自同一套小型算术题，仍需独立题集检验，不能外推到开放式数学推理。

## 复现实验

实验环境为 Windows 11、Python 3.12.4 和 RTX 3050 Laptop 4 GB。首次运行下载约 269 MB 的模型参数。使用 BF16 的 CUDA 设备或 CPU，单次全量复跑覆盖三个训练种子。

在仓库根目录用 PowerShell 创建环境并运行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

首次运行需要 Git 和网络。后续命令中的 python 均指该虚拟环境的解释器。可单独执行 `python prepare.py` 下载必要输入，使用 `--references` 可同时获取参考仓库。准备完成后，使用上述虚拟环境运行 `python reproduce.py --offline` 可离线重跑。已有首轮结果时可加 `--v2-only`。脚本会先将旧结果备份至 history。

- [run.py](run.py) 实现原版和首轮对照，[run_v2.py](run_v2.py) 实现本轮方法。
- [analyze.py](analyze.py) 从本地详细输出重算统计并检查一致性。复跑写入 results 与 results_v2，不会改写 benchmarks 下的交付快照。
- [benchmarks/v1](benchmarks/v1) 与 [benchmarks/v2](benchmarks/v2) 只保留小型记录。大文件和上游仓库由 .gitignore 排除。
- `python -m unittest discover -s tests -v` 用标准库离线检查结果快照与 PPT 结构，无需显卡或训练。GitHub Actions 运行相同检查。

在本机上，SmolLM2-135M 使用 BF16。首轮在最后 12 层的 Q、V 投影加入秩 8 的 LoRA，共训练 184,320 个参数。本轮改为隔层覆盖 15 层，秩提高到 16，共训练 460,800 个参数。KL 取训练批次均值。

[第三方许可说明](LICENSE.md)。
