# 图 6　模型测试准确率与训练时延

本目录对应 0–700 秒的 PDD、DU-PDD、MDU-PDD 三条曲线。只保留本次实验使用的训练实现。运行命令前先进入本目录。

## 重画论文图

在 MATLAB 中进入 `figures`，运行 `plot_fig6` 即可。只需要 `plot_fig6.m` 和同目录的 `curves.csv`。脚本导出两张单图和一张带 (a)、(b) 标题的合图，格式有 FIG、矢量 PDF、EPS 和 PNG。坐标标题为 15.4 pt，刻度和图例为 14 pt。图号和总图注由论文排版时添加。

也可在能找到 MATLAB 的终端执行以下命令。第一个命令只用 Python 和 NumPy，第二个命令将文件写到 `work/paper/`。如果 MATLAB 未加入 PATH，可设置环境变量 `MATLAB_EXE` 指向可执行文件。

```bash
python run_fig6.py check
python run_fig6.py plot
```

横轴是累计建模训练时延，排除求解器时间。上图使用逐轮全局模型测试准确率。下图对 20 个客户端的本地测试准确率等权平均，再计算最近 5 轮均值。开头不足 5 轮时用已有记录。表中保留初始点和全部实测轮次，绘图时将横轴限制在 700 秒。

| 方法 | 通信轮数 | 首次达到 700 秒的轮次 | 固定资源分配输入 |
|---|---:|---:|---|
| PDD | 207 | 207 | original_pdd.npz |
| DU-PDD | 200 | 122 | original_plan.npz |
| MDU-PDD | 229 | 229 | original_mdu.npz |

## 重新训练大模型和小模型

训练使用 Linux 或 WSL、CUDA 和 Python 3.10。原服务器使用 PyTorch 2.5.1+cu124。请根据 CUDA 环境安装匹配的 torch 和 torchvision，再按 `requirements.txt` 补齐依赖。使用随附的定制 FedLab 模块。训练入口是本目录的 `run_fig6.py`，上一级目录的 `train.py` 属于其他实验。

- `--datasets` 指向包含 `CIFAR10/cifar-10-batches-py/` 和 `googlenet_cinic10.pth` 的目录。在 hackx 上默认使用 `/home/hackx/wax/FedFT_optimization_1109/datasets`。各输入的 SHA-256 和文件大小见 `inputs/input_manifest.json`。
- 为精确复用原划分，可通过 `--cache` 传入原实验的 `cache/alpha050_seed42`，程序复制并校验 61 份分片。省略时按照同一代码和种子生成，检查客户端样本数和标签直方图。新生成的分片若与原文件哈希不同，会打印提示。
- 默认在一张 GPU 上依次运行三个方法，`--gpu` 指定卡号。使用 `--method PDD`、`--method DU-PDD` 或 `--method MDU-PDD` 可分开运行。中断后在同一条命令后加 `--resume`。另一次实验请换用新的 `--work` 路径。

在 hackx 上复用原划分并训练三种方法的示例如下。

```bash
python run_fig6.py train --gpu 0 --work work/run1 --cache /data/hackx/wax/FedFT_optimization_1109/experiments/local40flip05a_zVSZl2sE/cache/alpha050_seed42
```

三个方法一起运行时会自动汇总。分开运行时，三组训练完成后再执行第一条命令。第二条命令只绘制新结果。也可将 `work/run1/figures/` 带回本机，在 MATLAB 中执行 `plot_fig6`。

```bash
python run_fig6.py collect --work work/run1
python run_fig6.py plot --new --work work/run1
```

原数据为 CIFAR-10，Dirichlet α = 0.5，训练与测试划分种子为 42 和 43。大模型用各客户端补样后固定抽取的 3%，小模型使用全部补样数据。大模型每轮训练 2 个 epoch，小模型 3 个，batch size 均为 128。小模型水平翻转概率 5%，全连接层 Dropout 为 0.45，增强图和原图损失权重分别为 0.40、0.60，按训练探针损失调整学习率。训练不依赖历史测试曲线。

## 资源分配代码

本次训练直接使用 `inputs/` 下的三份资源分配表。表内保存每轮信道、入选客户端、带宽、CPU 分配和时延。每轮至少选 5 个客户端，每个客户端下载 25.6 Mbit，每个入选客户端上传 25.6 Mbit。三个文件名中的 original 表示这次实际读取的固定输入。

只有单独核验或重新求解时才用到同级的 `../fig5_latency_300/solver`。可用 `--shared` 指定其位置。图 6 自己的固定通信量模型保留在 `radio/`，共享文件在使用前按 `radio/shared.json` 校验。以下三个命令依次用于复算各轮时延、检查前后向传播与 PDD 第 51 轮、重新求解并对照论文输入。前两个命令使用临时目录，第三个命令需要全新的工作目录。

```bash
python run_radio.py check
python run_radio.py smoke
python run_radio.py fit --work work/radio1
```

重新求解使用 CPU。PDD 阻尼为 0.005，两个展开网络各训练 300 步再固定权重。先对 200 轮基础信道求解，随后用原 200 轮分配表作为扩展起点，分别复算绿线和红线的额外轮次。重算结果与原表分开存放，不会替换默认训练输入。不同 PyTorch 或数值库版本可能造成差异，程序会报告校验失败。

## 来源与合并

- 2026-12-29 从 hackx 的 `/data/hackx/wax/FedFT_optimization_1109/experiments/local40flip05a_zVSZl2sE` 拉取训练源码、分配表、数据划分信息及逐轮指标。三组指标重新汇总得到的 639 行和服务器的 `curves.csv` 逐字节一致。
- `training/` 中的 7 个训练文件为服务器原文件。`measure.py` 沿用本次实验的统计逻辑，去掉对历史对照实验的依赖，改为直接核验当前资源分配表与每轮的 20 条客户端记录。`run_fig6.py` 负责在独立工作目录中准备数据与启动训练。
- `project/` 源自 `/home/hackx/wax/FedFT_optimization_1109`。只保留本图实际需要的 FedLab 模块，精简包初始化导入，自动选卡时才导入 pynvml。模型、数据划分、损失函数和训练更新保持原实现。
- 资源分配源码取自同一服务器的 `pdd200_a050_legacy_cbiejf4y`、`mdu700_9J7vgcQ3`、`pdd700_8YS9Xi2X`，只取生成本图输入的求解代码。与图 5 共用 13 份文件，其中 12 份逐字节相同，另 1 份共用经核对一致的信道采样函数。重算入口清理了旧任务重用分支，并按当前训练记录核验新生成的网络权重。
- `figures/plot_fig6.m` 来自本机最终论文排版。沿用原图的 CSV，未收录旧图注版本、其他训练方案、数据集、预训练权重、断点或训练日志。
