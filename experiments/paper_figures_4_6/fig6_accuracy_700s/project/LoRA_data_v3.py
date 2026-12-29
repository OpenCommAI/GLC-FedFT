import torch
import numpy as np
import torch.nn as nn
from torchvision.models import googlenet
from fedlab.contrib.algorithm.basic_server import SyncServerHandler_LoRA
from fedlab.contrib.algorithm.basic_client import LoRASerialClientTrainer
from fedlab.models.LeNet import LeNet5
from fedlab.models.GoogleNet import GoogleNetLoss
from fedlab.models.GoogleNet_Feature import CIFARFeatureExtractor
from fedlab.contrib.dataset.pathological_mnist import PathologicalCIFAR10_v1, PathologicalMNIST_v1
from fedlab.utils.functional import evaluate, fuse_lora_into_model, apply_lora_ab_temporarily


class FedLoRATrainingSystem:
    def __init__(
        self,
        device="cuda",
        client_resources=None,
        global_epochs=2,
        local_epochs=3,
        total_clients=20,
        com_round=200,
        sample_ratio=0.2,
        extractor_ema_beta=0.6,
        extractor_update_warmup=0,
        extractor_update_interval=1,
    ):
        self.device = torch.device(device)
        self.total_clients = total_clients
        self.com_round = com_round
        self.sample_ratio = sample_ratio

        self.global_criterion = None
        self.local_criterion = None
        self.trainer = None
        self.handler = None
        self.extractor = None
        self.cifar = None
        self.google_test_loader = None
        self.client_resources = client_resources
        self.global_epochs = global_epochs
        self.local_epochs = local_epochs
        self.extractor_ema_beta = extractor_ema_beta
        self.extractor_update_warmup = extractor_update_warmup
        self.extractor_update_interval = extractor_update_interval

    def setup(self):
        """初始化所有组件：模型、数据集、服务器、客户端。"""
        # ===== Feature Extractor =====
        # self.extractor = CIFARFeatureExtractor(
        #     pretrained_path="/home/kemove/fed_LoRA_v2/googlenet_emnist_digits_pretrain.pth"
        # ).to(self.device)

        self.extractor = CIFARFeatureExtractor(
            pretrained_path="/home/goodlab/ymx/FedFT_optimization_0511/datasets/googlenet_cinic10.pth"
        ).to(self.device)

        # ===== Models =====
        global_model = googlenet(weights=None, aux_logits=True)
        global_model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        global_model.transform_input = False
        global_model.fc = nn.Linear(1024, 10)
        if global_model.aux1 is not None: global_model.aux1.fc2 = nn.Linear(1024, 10)
        if global_model.aux2 is not None: global_model.aux2.fc2 = nn.Linear(1024, 10)

        # 加载预训练
        # sd = torch.load("/home/kemove/fed_LoRA_v2/datasets/CINIC10/googlenet_cinic10.pth", map_location="cpu")
        # if any(k.startswith("module.") for k in sd):
        #     sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        # global_model.load_state_dict(sd, strict=True)

        sd = torch.load("/home/goodlab/ymx/FedFT_optimization_0511/datasets/googlenet_cinic10.pth", map_location="cpu")
        # sd = torch.load("/home/kemove/fed_LoRA_v2/googlenet_emnist_digits_pretrain.pth", map_location="cpu")
        if any(k.startswith("module.") for k in sd): 
            sd = {k.replace("module.","",1): v for k,v in sd.items()}
        global_model.load_state_dict(sd, strict=True)

        def reset_lin(m):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None: nn.init.zeros_(m.bias)
        reset_lin(global_model.fc)
        if global_model.aux1 is not None: reset_lin(global_model.aux1.fc2)
        if global_model.aux2 is not None: reset_lin(global_model.aux2.fc2)
        local_model = LeNet5(num_classes=10).to(self.device)
        global_model = global_model.to(self.device)
        

        # # 多GPU
        # if torch.cuda.device_count() > 1:
        #     global_model = nn.DataParallel(global_model)
        #     local_model = nn.DataParallel(local_model)

        # ===== Server =====
        self.handler = SyncServerHandler_LoRA(
            model=global_model,
            num_clients=self.total_clients,
            global_round=self.com_round,
            sample_ratio=self.sample_ratio
        )

        # ===== Client Trainer =====
        self.trainer = LoRASerialClientTrainer(
            global_model=global_model,
            local_model=local_model,
            num_clients=self.total_clients,
            cuda=True,
            device=self.device,
            extractor=self.extractor,
            min_rank=6,   #(2,8)(3,9)(4,10)(5,11)(6,12)
            max_rank=12,
            lora_alpha=12,
            param_strategy='factorized',
            use_googlenet_loss=True,
            aux_weight=0.2
        )
        self.trainer.setup_optim(epochs=self.global_epochs, batch_size=128, lr=0.0005)
        self.trainer.setup_optim_local(epochs=self.local_epochs, batch_size=128, lr=0.001)
        self.trainer.client_resources = self._initialize_with_resources(self.client_resources)

        # ===== Dataset =====

        
        # self.cifar = PathologicalMNIST_v1(
        #     root='./datasets/fashion-mnist',
        #     path='./datasets/fashion-mnist/pathsfashion-mnist',
        #     num_clients=100,
        #     enhancer=self.extractor,
        #     partition='dirichlet',
        #     alpha=50.0,
        #     global_frac=0.03,
        #     preprocess=True,
        #     personal_expand=5.0,
        #     personal_min=500,
        #     extras_replace=True,
        #     balance_extras=True
        # )
        self.cifar = PathologicalCIFAR10_v1(
            root='./datasets/CIFAR10/',
            path='./datasets/CIFAR10/pathcifar10',
            num_clients=self.total_clients,
            enhancer=self.extractor,
            partition='dirichlet',
            alpha=0.01,
            global_frac=0.03,
            preprocess=True,
            personal_expand=5.0,
            personal_min=2500,
            extras_replace=True,
            balance_extras=True
        )
        self.cifar.preprocess(download=True)
        self.trainer.setup_dataset(self.cifar)

        # ===== Loss & Loader =====
        self.google_test_loader = self.cifar.get_dataloader(type="global_test", batch_size=256, shuffle=False)
        self.global_criterion = GoogleNetLoss(aux_weight=0.2)
        self.local_criterion = nn.CrossEntropyLoss()

        # ===== Extractor 同步 =====
        if isinstance(self.handler._model, nn.DataParallel):
            current_global = self.handler._model.module
        else:
            current_global = self.handler._model
        dev = next(current_global.parameters()).device
        self.extractor.teacher_model = current_global
        self.extractor.teacher_device = dev
        self.extractor.to(dev)
        self.extractor.eval()

    def _initialize_with_resources(self, resources_array):
        resource_dict = {}
        for client_id, resource_value in enumerate(resources_array):
            resource_dict[client_id] = resource_value
        return resource_dict

    def Fed_training(self, tensor_data):
        """执行一次联邦训练聚合过程"""
        sampled_clients = [np.int64(i) for i, val in enumerate(tensor_data.tolist()) if val >= 0.6]
        nums = len(sampled_clients)
        broadcast = self.handler.downlink_package

        local_id_list = list(range(self.handler.num_clients))

        client_grad_norms = self.trainer.local_process(
            broadcast,
            sampled_clients,
            local_id_list=local_id_list
        )

        uploads = self.trainer.uplink_package
        for pack in uploads:
            finished, grad_norm_sq = self.handler.load(pack, nums)


        current_global = (
            self.handler._model.module if isinstance(self.handler._model, nn.DataParallel)
            else self.handler._model
        )
        dev = next(current_global.parameters()).device
        should_update_extractor = (
            self.trainer.current_round >= self.extractor_update_warmup
            and self.trainer.current_round % self.extractor_update_interval == 0
        )
        if should_update_extractor:
            new_teacher = fuse_lora_into_model(
                current_global,
                getattr(self.handler, "_agg_lora", None),
                device=dev,
                clone=True
            )
            self.extractor.sync_from_teacher_ema(
                new_teacher,
                device=dev,
                beta=self.extractor_ema_beta,
                freeze=True
            )
        else:
            self.extractor.eval()

        # 全局模型评估
        with apply_lora_ab_temporarily(current_global, getattr(self.handler, "_agg_lora", None)):
            loss_global, acc_global = evaluate(current_global, self.global_criterion, self.google_test_loader)

        # 局部模型评估：同时记录 train_personal 和 test，画图时可区分 train/test loss。
        acc_train_local, loss_train_local, _, _ = self.evaluate_multiple_clients(
            local_id_list, self.trainer, self.local_criterion, self.cifar, split="train_personal"
        )
        acc_test_local, loss_test_local, accuracies, losses = self.evaluate_multiple_clients(
            local_id_list, self.trainer, self.local_criterion, self.cifar, split="test"
        )
        # client_train_loader = self.cifar.get_dataloader(id=18, type="train_personal", batch_size=256, shuffle=False)
        # client_test_loader = self.cifar.get_dataloader(id=18, type="test", batch_size=256, shuffle=False)
        # # loss_local1, acc_local1 = evaluate(self.trainer._client_local_models.get(19), self.local_criterion, client_train_loader)
        # loss_local, acc_local = evaluate(self.trainer._client_local_models.get(18), self.local_criterion, client_test_loader)

        print(f"Global Model Accuracy: {acc_global:.4f}, Loss: {loss_global:.4f}")
        print(f"Local Train Accuracy: {acc_train_local:.4f}, Loss: {loss_train_local:.4f}")
        print(f"Local Test Accuracy: {acc_test_local:.4f}, Loss: {loss_test_local:.4f}")
        # print(f"Model Accuracy: {accuracies:.4f}, Loss: {losses:.4f}")
        # acc_str = ", ".join(f"{a:.4f}" for a in accuracies)
        # loss_str = ", ".join(f"{l:.4f}" for l in losses)

        # print(f"Accuracies: [{acc_str}]")
        # print(f"Losses: [{loss_str}]")

        return acc_global, loss_global, acc_train_local, loss_train_local, acc_test_local, loss_test_local
    
    def evaluate_multiple_clients(self, client_ids, trainer, criterion, cifar, split="test"):
        accuracies = []  # 存储每个客户端的准确率
        losses = []
        for client_id in client_ids:
            # 加载数据
            client_test_loader = cifar.get_dataloader(id=client_id, type=split, batch_size=256, shuffle=False)
            
            # 获取客户端的局部模型
            local_model = trainer._client_local_models.get(client_id)
            
            # 评估模型
            loss_local, acc_local = evaluate(local_model, criterion, client_test_loader)
            
            # 将准确率添加到列表
            accuracies.append(acc_local)
            losses.append(loss_local)
        
        # 计算并返回平均值
        average_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0
        average_loss = sum(losses) / len(losses) if losses else 0
        return average_accuracy, average_loss, accuracies, losses







# from json import load
# import os
# import argparse
# import random
# from copy import deepcopy
# from munch import Munch

# import sys
# import torch
# import time
# from torch import nn
# from torch.utils.data import DataLoader
# import torchvision
# import torchvision.transforms as transforms
# from torchvision.models import googlenet, GoogLeNet_Weights


# from fedlab.utils.aggregator import Aggregators
# from fedlab.utils.serialization import SerializationTool
# from fedlab.utils.functional import evaluate, get_best_gpu

# from fedlab.models.GoogleNet import create_googlenet_mnist
# from fedlab.models.LeNet import LeNet5
# from fedlab.models.ResNet import CifarResNet
# from fedlab.models.GoogleNet_Feature import MNISTFeatureExtractor, CIFARFeatureExtractor
# from fedlab.models.mlp import MLP
# from fedlab.models.cnn import CNN_MNIST
# from fedlab.contrib.algorithm.basic_server import SyncServerHandler_LoRA
# from fedlab.contrib.algorithm.basic_client import ModelSerialClientTrainer, LoRASerialClientTrainer,_PostTransformDataset
# from fedlab.contrib.dataset.pathological_mnist import PathologicalMNIST, PathologicalCIFAR10, PathologicalCIFAR10_v1
# from fedlab.contrib.dataset.partitioned_mnist import PartitionedMNIST
# from fedlab.models.GoogleNet import GoogleNetLoss
                                                                   
# from fedlab.utils.functional import evaluate, setup_seed
# from torch import serialization
# from fedlab.contrib.dataset.basic_dataset import BaseDataset, EnhancedDataset
# import matplotlib.pyplot as plt
# import numpy as np
# from pandas import DataFrame


# def set_all_seeds(seed):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(seed)
#         torch.cuda.manual_seed_all(seed)
#         torch.backends.cudnn.deterministic = True
#         torch.backends.cudnn.benchmark = False
#     os.environ['PYTHONHASHSEED'] = str(seed)

# # 设置种子
# set_all_seeds(42)
# serialization.add_safe_globals([BaseDataset])
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # GPU 0,1
# device = torch.device("cuda")
# # Configuration
# args = Munch()
# args.total_client = 20
# args.com_round = 200
# args.sample_ratio = 0.2
# args.batch_size = 200
# args.epochs = 2
# args.lr = 0.0005
# args.alg = "fedavg" 

# args.preprocess = False
# args.seed = 0

# args.local_epochs = 3
# args.local_lr = 0.001
# args.mu = 0.3           # Weight for enhanced data in loss function

# args.use_googlenet = True       # NEW: Enable GoogleNet
# args.use_googlenet_loss = True  # NEW: Use GoogleNet loss function
# args.aux_weight = 0.2           # NEW: Weight for auxiliary losses

# # LoRA parameter configuration
# args.min_rank = 6          # Minimum LoRA rank 
# args.max_rank = 12       # Maximum LoRA rank
# args.lora_alpha = 12      # LoRA scaling factor 
# args.lora_strategy = 'factorized'       # 'factorized'/'product'/'hybrid'
# args.personalized = True

# nums = []
# setup_seed(args.seed)

# import contextlib, warnings
# import torch
# import torch.nn as nn
# from copy import deepcopy

# from torchvision import transforms
# from torchvision.models import GoogLeNet_Weights
# from torch.utils.data import Dataset, DataLoader
# def fuse_lora_into_model(
#     model: nn.Module,
#     lora_ab_dict: dict | None,
#     *,
#     include_conv: bool = True,
#     allow_autotranspose: bool = True,
#     device: torch.device | None = None,
#     clone: bool = True,          # True: 返回深拷贝融合后的新模型；False: 在原模型上原地融合
#     strict_key_variant: bool = True  # True: 先用原名匹配，不行再用 name.replace('.', '_')
# ) -> nn.Module:
#     """
#     将 lora_ab_dict 中的增量（key -> {'AB': delta}）融合到模型权重上。
#     - 与 apply_lora_ab_temporarily 的逻辑一致（线性支持转置，卷积支持维度置换）。
#     - 默认深拷贝模型后融合，原模型不变；可通过 clone=False 改为原地融合。

#     返回：融合完成后的模型（副本或原对象，取决于 clone）
#     """
#     if lora_ab_dict is None or len(lora_ab_dict) == 0:
#         return deepcopy(model.module if isinstance(model, nn.DataParallel) else model) if clone else model

#     # 取到“裸模型”
#     base = model.module if isinstance(model, nn.DataParallel) else model
#     fused = deepcopy(base) if clone else base
#     if device is not None:
#         fused = fused.to(device)

#     modules = dict(fused.named_modules())

#     def _pick_key(k: str) -> str | None:
#         """与你的上下文管理器保持一致的 key 选择策略。"""
#         if strict_key_variant:
#             if k in lora_ab_dict:
#                 return k
#             alt = k.replace('.', '_')
#             return alt if alt in lora_ab_dict else None
#         else:
#             # 宽松一些：原名优先，然后 alt
#             if k in lora_ab_dict:
#                 return k
#             alt = k.replace('.', '_')
#             return alt if alt in lora_ab_dict else None

#     with torch.no_grad():
#         for name, m in modules.items():
#             is_linear = isinstance(m, nn.Linear)
#             is_conv   = include_conv and isinstance(m, nn.Conv2d)
#             if not (is_linear or is_conv) or not hasattr(m, "weight"):
#                 continue

#             key = _pick_key(name)
#             if key is None:
#                 continue

#             payload = lora_ab_dict.get(key, None)
#             if not isinstance(payload, dict) or ('AB' not in payload) or (payload['AB'] is None):
#                 continue

#             W = m.weight
#             delta = payload['AB'].to(device=W.device, dtype=W.dtype)

#             # 与 apply_lora_ab_temporarily 保持相同的自适配逻辑
#             if is_linear:
#                 if delta.shape != W.shape and allow_autotranspose and delta.ndim == 2 and delta.t().shape == W.shape:
#                     delta = delta.t().contiguous()
#             elif is_conv:
#                 if delta.shape != W.shape and allow_autotranspose and delta.ndim == 4:
#                     # 试一把 in/out 通道对换
#                     if delta.permute(1, 0, 2, 3).shape == W.shape:
#                         delta = delta.permute(1, 0, 2, 3).contiguous()

#             if delta.shape != W.shape:
#                 warnings.warn(f"[fuse_lora] shape mismatch at {name}: delta{tuple(delta.shape)} vs W{tuple(W.shape)}; skip.")
#                 continue

#             W.add_(delta)

#     return fused

# @contextlib.contextmanager
# def apply_lora_ab_temporarily(model: nn.Module, lora_ab_dict: dict,
#                               include_conv: bool = True, allow_autotranspose: bool = True):
#     mdl = model.module if isinstance(model, nn.DataParallel) else model
#     modules = dict(mdl.named_modules())
#     backups = {}

#     def _key(k):
#         return k if k in lora_ab_dict else k.replace('.', '_')

#     try:
#         with torch.no_grad():
#             for name, m in modules.items():
#                 is_linear = isinstance(m, nn.Linear)
#                 is_conv   = include_conv and isinstance(m, nn.Conv2d)
#                 if not (is_linear or is_conv) or not hasattr(m, 'weight'):
#                     continue

#                 key = _key(name)
#                 if key not in lora_ab_dict: 
#                     continue
#                 payload = lora_ab_dict[key]
#                 if not isinstance(payload, dict) or 'AB' not in payload or payload['AB'] is None:
#                     continue

#                 W = m.weight
#                 delta = payload['AB'].to(device=W.device, dtype=W.dtype)

#                 if is_linear:
#                     if delta.shape != W.shape and allow_autotranspose and delta.ndim == 2 and delta.t().shape == W.shape:
#                         delta = delta.t().contiguous()
#                 elif is_conv:
#                     if delta.shape != W.shape and allow_autotranspose and delta.ndim == 4:
#                         if delta.permute(1,0,2,3).shape == W.shape:
#                             delta = delta.permute(1,0,2,3).contiguous()

#                 if delta.shape != W.shape:
#                     warnings.warn(f"[apply_lora] shape mismatch at {name}: delta{tuple(delta.shape)} vs W{tuple(W.shape)}; skip.")
#                     continue

#                 backups[name] = (W.data.clone(),
#                                  m.bias.data.clone() if getattr(m, 'bias', None) is not None else None)
#                 W.data.add_(delta)

#         yield

#     finally:
#         with torch.no_grad():
#             for name, m in modules.items():
#                 if name not in backups: 
#                     continue
#                 w_b, b_b = backups[name]
#                 m.weight.data.copy_(w_b)
#                 if getattr(m, 'bias', None) is not None and b_b is not None:
#                     m.bias.data.copy_(b_b)


# # 公共增强的测试集
# extractor = CIFARFeatureExtractor(pretrained_path="/home/ubuntu/fed_LoRA_v2/googlenet_cinic10_imagenet.pth").to(device)

# # Models
# # local_model = CifarResNet(num_classes=10)
# local_model = LeNet5()  # Local personalized model
# local_model = local_model.to(device)
# #  加载cinic训练的googlenet
# global_model = googlenet(weights=None, aux_logits=True)
# global_model.conv1 = nn.Conv2d(3,64,kernel_size=3,stride=1,padding=1,bias=False)
# global_model.transform_input = False
# global_model.fc = nn.Linear(1024, 10)
# if global_model.aux1 is not None: global_model.aux1.fc2 = nn.Linear(1024, 10)
# if global_model.aux2 is not None: global_model.aux2.fc2 = nn.Linear(1024, 10)

# sd = torch.load("/home/ubuntu/fed_LoRA_v2/datasets/CINIC10/googlenet_cinic10.pth", map_location="cpu")
# if any(k.startswith("module.") for k in sd): 
#     sd = {k.replace("module.","",1): v for k,v in sd.items()}
# global_model.load_state_dict(sd, strict=True)

# def reset_lin(m):
#     nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
#     if m.bias is not None: nn.init.zeros_(m.bias)
# reset_lin(global_model.fc)
# if global_model.aux1 is not None: reset_lin(global_model.aux1.fc2)
# if global_model.aux2 is not None: reset_lin(global_model.aux2.fc2)

# global_model = global_model.to(device)

# if torch.cuda.device_count() > 1:
#     global_model = nn.DataParallel(global_model)
#     local_model = nn.DataParallel(local_model)


# if args.alg == "fedavg":
#     # Server handler
#     handler = SyncServerHandler_LoRA(
#         model=global_model,
#         num_clients=args.total_client,
#         global_round=args.com_round,
#         sample_ratio=args.sample_ratio
#         # _agg_lora = True,

#     )

#     trainer = LoRASerialClientTrainer(
#         global_model=global_model,
#         local_model=local_model,
#         num_clients=args.total_client,
#         cuda=True,
#         device=torch.device("cuda"),
#         extractor=extractor,
#         min_rank=args.min_rank,   
#         max_rank=args.max_rank,          
#         lora_alpha=args.lora_alpha,      
#         param_strategy=args.lora_strategy, 
#         use_googlenet_loss=args.use_googlenet_loss,
#         aux_weight=args.aux_weight,
#     )
#     trainer.setup_optim(args.epochs, args.batch_size, args.lr)
#     trainer.setup_optim_local(args.local_epochs, args.batch_size, args.local_lr)
#     g_alloc = torch.Generator(device="cpu").manual_seed(2025)

#     trainer.client_resources = {
#         cid: int(torch.randint(1, 6, (1,), generator=g_alloc).item())
#         for cid in range(args.total_client)
#     }


# cifar = PathologicalCIFAR10_v1(
#     root='./datasets/CIFAR10/',
#     path='./datasets/CIFAR10/pathcifar10',
#     num_clients=args.total_client,
#     enhancer=extractor,
#     partition='dirichlet',
#     alpha=10.0,
#     global_frac=0.03,
#     preprocess=True,          # 自动划分
#     personal_expand=5.0,      # 放大到≈2×
#     personal_min=2500,        # 或者设一个最低数
#     extras_replace=True,     # 尽量不重复（池不够自动兜底放回）
#     balance_extras=True       # 均衡补齐，避免类别塌缩
# )


# cifar.preprocess(download=True)
# trainer.setup_dataset(cifar)

# # global test
# google_test_loader = cifar.get_dataloader(type="global_test", batch_size=256, shuffle=False)
# global_criterion = GoogleNetLoss(aux_weight=0.2)
# local_criterion = nn.CrossEntropyLoss()


# if isinstance(handler._model, torch.nn.DataParallel):
#     current_global = handler._model.module
# else:
#     current_global = handler._model
# dev = next(current_global.parameters()).device

# extractor.teacher_model = current_global
# extractor.teacher_device = dev
# extractor.to(dev)
# extractor.eval()



# # while handler.if_stop is False:
# def Fed_training(tensor_data):
#     # Server side: sample clients
#     sampled_clients = [np.int64(i) for i, val in enumerate(tensor_data.tolist()) if val == 1.0]
#     broadcast = handler.downlink_package

#     # Client side: enhanced training process
#     client_grad_norms = trainer.local_process(
#         broadcast, 
#         sampled_clients,
#         local_id_list=list(range(handler.num_clients))
#     )
    
#     uploads = trainer.uplink_package

#     # Server side: aggregate updates
#     for pack in uploads:
#         grad_norm_sq = handler.load(pack)

#     current_global = handler._model.module if isinstance(handler._model, nn.DataParallel) else handler._model
#     new_teacher = fuse_lora_into_model(
#             current_global,
#             getattr(handler, "_agg_lora", None),
#             device=dev,      
#             clone=True    
#         )
#     extractor.sync_from_teacher(new_teacher, device=dev, freeze=True)

    

#     with apply_lora_ab_temporarily(current_global, getattr(handler, "_agg_lora", None)):
#         loss_global, acc_global = evaluate(current_global, global_criterion, google_test_loader)

#     client_train_loader = cifar.get_dataloader(id= 19, type="train_personal", batch_size=256, shuffle=False)
#     client_test_loader = cifar.get_dataloader(id=19, type="test", batch_size=256, shuffle=False)
#     loss_local1, acc_local1 = evaluate(trainer._client_local_models.get(19), local_criterion, client_train_loader)
#     loss_local, acc_local = evaluate(trainer._client_local_models.get(19), local_criterion, client_test_loader)


#     print(f"Global Model Accuracy: {acc_global:.4f}")
#     print(f"Global Model Loss: {loss_global:.4f}")
#     print(f"Local Model Accuracy: {acc_local:.4f}")
#     print(f"Local Model Loss: {loss_local:.4f}")
#     return grad_norm_sq, client_grad_norms, acc_global, loss_global, acc_local, loss_local

# # with open("loss_log.txt", "a") as f:
#     # f.write(f"{nums},{accuracy_global},{accuracy_train_pfl},{accuracy_test_pfl},{loss_train_pfl},{loss_test_pfl}\n")
