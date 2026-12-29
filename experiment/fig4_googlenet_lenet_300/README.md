# 图 4 · 三组基线的本地平均测试损失

| 方法 | 训练入口 | 轮次与模型 |
|---|---|---|
| Local FT | `python run_training.py local` | LeNet，从第 200 轮续训至第 300 轮 |
| LAM-assisted FT | `python run_training.py fixed` | 固定 GoogLeNet 辅助 LeNet，从第 200 轮续训至第 300 轮 |
| FedDPA-T | `python run_training.py feddpa` | 冻结随机初始化的 LeNet，训练双 LoRA，300 轮余弦退火 |

## 训练环境和输入

训练需要 Linux、CUDA、PyTorch、NumPy 和原项目的 FedLab 数据类。设置 `CUDA_VISIBLE_DEVICES` 选择一张卡。入口会链接上一级的 `legacy_data.py`、`models.py` 及外部输入，默认将结果写入 `work/`。中断后给原命令追加 `--resume`。通过 `--source-root` 指定原始实验目录，通过 `--work-dir` 指定独立的输出目录。

- Local FT 和 LAM-assisted FT 需要 `fig4_continue_300_20261214/` 中的 `g/inputs/`、`parents.json`、`parents/local/metrics.json`、`parents/fixed/metrics.json`、`parents/fixed/progress.pt` 和 `local_students_200.npz`。检查 `paths.json` 中的数据缓存、FedLab 根目录、GoogLeNet 权重和固定特征路径。第 201 至 300 轮的学习率为 1e-5。
- FedDPA-T 需要 `feddpa_cosine_300_20261214/` 中的 `runtime/inputs/` 和 `historical_expected.json`，以及 `fig4_continue_300_20261214/f/runs/feddpa/` 中的配置、指标、报告和第 0 轮评估。

## 绘图

三组训练完成后，提供本地的 `figures/comparison_metrics_four.csv` 作为历史输入。程序读取 Local FT 和 LAM-assisted FT 的第 0 至 200 轮记录，核对训练历史。运行 `python run_training.py plot`，在 `work/figures/` 下生成 `comparison_metrics_three.csv` 和 `test_ce_three_baselines` 的 PNG、PDF。绘图需要 Matplotlib 和 Times New Roman 字体。纵轴取 20 个客户端等权平均的测试交叉熵。
