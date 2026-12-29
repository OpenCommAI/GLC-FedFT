# 图 5 · 平均单轮时延

对应紫色图例为 `TNS-Net(adapted)`、绿色图例为 `Proposed algorithm` 的五线图。四种算法和穷举基准共用 20 个客户端、15 MHz、128 组固定测试信道和 300 个迭代点。每次先取各场景中最慢客户端的时延，再对 128 个场景取平均。第 51 轮的单个信道是测试集的首行。

这张图采用按 rank 变化的通信量。每台设备的下发量和每个入选端的上传量均为 `33214 × rank × 32` bit，rank 从设备算力映射到 6–12。大模型训练 2 个 epoch，小模型训练 3 个 epoch，计算量分别为 8 亿和 6 亿周期，保留小模型的 5 倍系数。两项训练并行，时延取两者的最大值，再加上下发和上传时延。固定 25.6 Mbit 实验使用另一组数据，未收录。

## 直接重画

在本目录运行 `python run_fig5.py plot`，只读入 `figures/curves.csv`，不会启动优化或训练。需要 Python 和 ReportLab。系统能找到 Poppler 的 `pdftoppm`、`pdftocairo` 时还会导出 PNG、SVG。原图使用 Windows 的 Times New Roman。输出在 `work/reference/`。

- `fig5_speed_paper.pdf` 为论文版，纵轴 0–20 秒。
- `fig5_speed_smooth.pdf` 为自适应纵轴的平滑版，`fig5_speed_raw.pdf` 为未平滑版。
- MATLAB 可在 `figures/` 下调用 `plot_fig5` 或 `plot_fig5(true)`。两个绘图脚本读取同一份 CSV。
- CSV 中以 `_display_s` 结尾的列使用两侧半径不超过 30 步、标准差 10 步的对称高斯平滑，靠近端点时缩短窗口。原始均值列用于定量比较。

## 在 Linux 服务器重新计算

将本目录整体放到服务器，用原实验的 CPU 环境运行。原环境使用 PyTorch 2.5.1 和 NumPy 1.26.4，另需 pandas、Matplotlib 和 ReportLab。PDD 使用 Linux 的 fork 和 CPU 亲和性接口。建议直接使用统一入口，底层脚本依赖工作目录中的相对路径。

```bash
python run_fig5.py all --work work/run1
```

也可用相同的 `--work work/run1` 分别运行下表命令，五项都完成后执行 `python run_fig5.py collect --work work/run1`。每次新实验选一个新的工作目录，防止混用历史结果。汇总会核对测试信道、参与人数和资源预算，依据各场景的实际分配重算时延，和各算法的记录交叉验证后，在 `work/run1/figures/` 生成新的 CSV 和图。重算不会覆盖随附的论文数据。

| 图例 | 单独运行的子命令 | 主要源文件 | 原图第 300 步（秒） |
|---|---|---|---:|
| Optimal solution | `optimal` | `solver/optimal/run_optimum.py`、`solver/common/rank_fig5_model.py` | 1.056626 |
| PDD | `pdd` | `solver/pdd/resume_run.py`、`solver/pdd/run_rank_pdd.py`、`solver/models/PDD.py` | 2.150973 |
| DU-PDD | `du` | `solver/du/run_selected.py`、`solver/du/train_stable.py`、`solver/models/unfolding_allnetwork.py` | 3.604586 |
| TNS-Net(adapted) | `tns` | `solver/tns/train_tns_channel.py` 的 `tns_csi` 分支 | 1.958743 |
| Proposed algorithm（MDU-PDD） | `mdu` | `solver/mdu/train_stable.py`、`solver/models/unfolding_allnetwork_meta.py` | 1.757072 |

PDD 实际执行 300 次外层迭代，入口覆盖基础配置的默认值。参与人数通过罚项控制，本次记录中各场景均选 5 人。两个展开网络每次更新包含 50 层。蓝线的学习率由原实验的验证集下降速度和时延共同选定，保留前 9 步 0.005、随后从 0.000467 开始的分段余弦调度，不再搜索其他蓝线版本。绿线和紫线保留生成这张图时的验证集选参流程。紫线的脚本联合计算两个独立分支，图中只取真实信道分支，属于适配实现。

## 代码来源与合并

本目录根据本地保存的 hackx 运行归档整理。在线 SSH 在握手时断开，未核查服务器运行结束后的改动。整理前按运行记录的 SHA-256 核对了所用源文件和输入。对应的 hackx 目录位于 `/home/hackx/wax/FedFT_optimization_1109/experiments/`。

- `fig5_target5714_IPjEry` 提供红线。
- `fig5_midpace_du05_upkOCV` 提供蓝线。
- `fig5_small5_HpV8n2` 提供绿线、紫线、穷举基准和共享输入。

统一入口和汇总程序为本次合并添加。两个同名训练脚本独立保留，公共模型、信道与配置各保存一份。入口会在每个任务的工作目录中恢复原始导入路径。共享采样文件只保留实际使用的函数，PDD 和穷举入口的文件校验清单已移除没有打包的辅助记录。Python 绘图脚本与 CSV 来自标注的 `legend_tns_net` 目录，MATLAB 脚本来自使用同一份数据的 `fig5_matlab_times14` 目录。未打包历史试验目录、模型权重及中间输出。
