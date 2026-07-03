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
    def __init__(self, device="cuda", client_resources=None, global_epochs=2, local_epochs=3, total_clients=20, com_round=200, sample_ratio=0.2):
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
            min_rank=10,   #(2,8)(3,9)(4,10)(5,11)(6,12)
            max_rank=16,
            lora_alpha=12,
            param_strategy='factorized',
            use_googlenet_loss=True,
            aux_weight=0.2
        )
        self.trainer.setup_optim(epochs=self.global_epochs, batch_size=128, lr=0.0005)
        self.trainer.setup_optim_local(epochs=self.local_epochs, batch_size=128, lr=0.001)
        self.trainer.client_resources = self._initialize_with_resources(self.client_resources)

        # ===== Dataset =====
        self.cifar = PathologicalCIFAR10_v1(
            root='./datasets/CIFAR10/',
            path='./datasets/CIFAR10/pathcifar10',
            num_clients=self.total_clients,
            enhancer=self.extractor,
            partition='dirichlet',
            alpha=0.5,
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

        client_grad_norms = self.trainer.local_process(
            broadcast,
            sampled_clients,
            local_id_list=list(range(self.handler.num_clients))
        )

        uploads = self.trainer.uplink_package
        for pack in uploads:
            finished, grad_norm_sq = self.handler.load(pack, nums)


        current_global = (
            self.handler._model.module if isinstance(self.handler._model, nn.DataParallel)
            else self.handler._model
        )
        dev = next(current_global.parameters()).device
        new_teacher = fuse_lora_into_model(
            current_global,
            getattr(self.handler, "_agg_lora", None),
            device=dev,
            clone=True
        )
        self.extractor.sync_from_teacher(new_teacher, device=dev, freeze=True)

        # 全局模型评估
        with apply_lora_ab_temporarily(current_global, getattr(self.handler, "_agg_lora", None)):
            loss_global, acc_global = evaluate(current_global, self.global_criterion, self.google_test_loader)

        # 局部模型评估
        local_id_list=list(range(self.handler.num_clients))
        acc_local, loss_local, accuracies, losses = self.evaluate_multiple_clients(local_id_list, self.trainer, self.local_criterion, self.cifar)
        # client_train_loader = self.cifar.get_dataloader(id=18, type="train_personal", batch_size=256, shuffle=False)
        # client_test_loader = self.cifar.get_dataloader(id=18, type="test", batch_size=256, shuffle=False)
        # # loss_local1, acc_local1 = evaluate(self.trainer._client_local_models.get(19), self.local_criterion, client_train_loader)
        # loss_local, acc_local = evaluate(self.trainer._client_local_models.get(18), self.local_criterion, client_test_loader)

        print(f"Global Model Accuracy: {acc_global:.4f}, Loss: {loss_global:.4f}")
        print(f"Local Model Accuracy: {acc_local:.4f}, Loss: {loss_local:.4f}")
        # print(f"Model Accuracy: {accuracies:.4f}, Loss: {losses:.4f}")
        # acc_str = ", ".join(f"{a:.4f}" for a in accuracies)
        # loss_str = ", ".join(f"{l:.4f}" for l in losses)

        # print(f"Accuracies: [{acc_str}]")
        # print(f"Losses: [{loss_str}]")

        return acc_global, loss_global, acc_local, loss_local
    
    def evaluate_multiple_clients(self, client_ids, trainer, criterion, cifar):
        accuracies = []  # 存储每个客户端的准确率
        losses = []
        for client_id in client_ids:
            # 加载数据
            client_test_loader = cifar.get_dataloader(id=client_id, type="test", batch_size=256, shuffle=False)
            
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
