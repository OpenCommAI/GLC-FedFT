# GLC-FedFT paper experiments

This directory contains the experiment source, configuration and input checksums. Supply the datasets, weights, generated inputs and prior run artifacts locally. The scripts retain their original path and checksum checks. Run each command from its experiment directory.

| Experiment | Entry point | External inputs |
| --- | --- | --- |
| [Figure 4](fig4_googlenet_lenet_300/README.md) | `run_training.py` | GoogLeNet weights, client caches, fixed features and prior run records. The continuation starts from round 200. |
| [Figure 5](fig5_latency_300/README.md) | `run_fig5.py` | Place the 128 test channels in `solver/common/test128.npy`. |
| [Figure 6](fig6_accuracy_700s/README.md) | `run_fig6.py` | Provide CIFAR-10 and GoogLeNet weights via `--datasets`, the three allocation plans listed in `training/protocol.py` under `inputs/`, and `radio/radio_inputs.npz` for radio reconstruction. |

Figure 4 includes the Local FT, fixed LAM-assisted FT and FedDPA-T baselines. The runners use the shared `models.py` and `legacy_data.py` files. The FedDPA runner checks the original model source checksum.

The figure scripts expect local CSV files under each figure's `figures/` directory. See the linked instructions for generating new results and plotting them.
