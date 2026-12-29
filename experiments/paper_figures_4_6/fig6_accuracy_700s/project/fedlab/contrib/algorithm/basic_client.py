# Copyright 2021 Peng Cheng Laboratory (http://www.szpclab.com/) and FedLab Authors (smilelab.group)

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from copy import deepcopy
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from ...core.client.trainer import ClientTrainer, SerialClientTrainer
from ...utils import Logger, SerializationTool
from fedlab.models.GoogleNet import GoogleNetLoss
from typing import List, Dict, Tuple, Any


class SGDClientTrainer(ClientTrainer):
    """Client backend handler, this class provides data process method to upper layer.

    Args:
        model (torch.nn.Module): PyTorch model.
        cuda (bool, optional): use GPUs or not. Default: ``False``.
        device (str, optional): Assign model/data to the given GPUs. E.g., 'device:0' or 'device:0,1'. Defaults to None.
        logger (Logger, optional): :object of :class:`Logger`.
    """
    def __init__(self,
                 model:torch.nn.Module,
                 cuda:bool=False,
                 device:str=None,
                 logger:Logger=None):
        super(SGDClientTrainer, self).__init__(model, cuda, device)

        self._LOGGER = Logger() if logger is None else logger

    @property
    def uplink_package(self):
        """Return a tensor list for uploading to server.

            This attribute will be called by client manager.
            Customize it for new algorithms.
        """
        return [self.model_parameters]

    def setup_dataset(self, dataset):
        self.dataset = dataset

    def setup_optim(self, epochs, batch_size, lr):
        """Set up local optimization configuration.

        Args:
            epochs (int): Local epochs.
            batch_size (int): Local batch size. 
            lr (float): Learning rate.
        """
        self.epochs = epochs
        self.batch_size = batch_size
        self.optimizer = torch.optim.SGD(self._model.parameters(), lr)
        self.criterion = torch.nn.CrossEntropyLoss()

    def local_process(self, payload, id):
        model_parameters = payload[0]
        train_loader = self.dataset.get_dataloader(id, self.batch_size)
        self.train(model_parameters, train_loader)

    def train(self, model_parameters, train_loader) -> None:
        """Client trains its local model on local dataset.

        Args:
            model_parameters (torch.Tensor): Serialized model parameters.
        """
        SerializationTool.deserialize_model(
            self._model, model_parameters)  # load parameters
        self._LOGGER.info("Local train procedure is running")
        for ep in range(self.epochs):
            self._model.train()
            for data, target in train_loader:
                if self.cuda:
                    data, target = data.cuda(self.device), target.cuda(self.device)

                outputs = self._model(data)
                loss = self.criterion(outputs, target)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        self._LOGGER.info("Local train procedure is finished")


class SGDSerialClientTrainer(SerialClientTrainer):
    """
    Train multiple clients in a single process.

    Customize :meth:`_get_dataloader` or :meth:`_train_alone` for specific algorithm design in clients.

    Args:
        model (torch.nn.Module): Model used in this federation.
        num_clients (int): Number of clients in current trainer.
        cuda (bool): Use GPUs or not. Default: ``False``.
        device (str, optional): Assign model/data to the given GPUs. E.g., 'device:0' or 'device:0,1'. Defaults to None.
        logger (Logger, optional): Object of :class:`Logger`.
        personal (bool, optional): If Ture is passed, SerialModelMaintainer will generate the copy of local parameters list and maintain them respectively. These paremeters are indexed by [0, num-1]. Defaults to False.
    """
    def __init__(self, model, num_clients, cuda=False, device=None, logger=None, personal=False) -> None:
        super().__init__(model, num_clients, cuda, device, personal)
        self._LOGGER = Logger() if logger is None else logger
        self.cache = []

    def setup_dataset(self, dataset):
        self.dataset = dataset

    def setup_optim(self, epochs, batch_size, lr):
        """Set up local optimization configuration.

        Args:
            epochs (int): Local epochs.
            batch_size (int): Local batch size. 
            lr (float): Learning rate.
        """
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.optimizer = torch.optim.SGD(self._model.parameters(), lr)
        self.criterion = torch.nn.CrossEntropyLoss()

    @property
    def uplink_package(self):
        package = deepcopy(self.cache)
        self.cache = []
        return package

    def local_process(self, payload, id_list):
        model_parameters = payload[0]
        for id in (progress_bar := tqdm(id_list)):
            progress_bar.set_description(f"Training on client {id}", refresh=True)
            data_loader = self.dataset.get_dataloader(id, self.batch_size)
            pack = self.train(model_parameters, data_loader)
            self.cache.append(pack)

    def train(self, model_parameters, train_loader):
        """Single round of local training for one client.

        Note:
            Overwrite this method to customize the PyTorch training pipeline.

        Args:
            model_parameters (torch.Tensor): serialized model parameters.
            train_loader (torch.utils.data.DataLoader): :class:`torch.utils.data.DataLoader` for this client.
        """
        self.set_model(model_parameters)
        self._model.train()

        for _ in range(self.epochs):
            for data, target in train_loader:
                if self.cuda:
                    data = data.cuda(self.device)
                    target = target.cuda(self.device)

                output = self.model(data)
                loss = self.criterion(output, target)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        return [self.model_parameters]


class CustomSerialClientTrainer(SGDSerialClientTrainer):
    """支持本地私有模型"""
    def __init__(self, model, local_model, num_clients, cuda=False, device=None, logger=None, personal=False,
                 extractor: nn.Module = None) -> None:
        super().__init__(model, num_clients, cuda, device, logger, personal)
        self.extractor = extractor if extractor is not None else None
        self._local_model = deepcopy(local_model) if local_model else None
        if self._local_model and cuda:
            self._local_model = self._local_model.to(self.device)      
    def setup_dataset(self, dataset):
        self.dataset = dataset
    @property
    def local_model(self) -> torch.nn.Module:
        """获取本地私有模型"""
        return self._local_model
    
    def setup_optim_local(self, epochs, batch_size, lr):
        self.local_epochs = epochs
        self.local_batch_size = batch_size
        self.local_lr = lr
        self.local_optimizer = torch.optim.SGD(self._local_model.parameters(), self.local_lr)
        self.local_criterion = torch.nn.CrossEntropyLoss()

    def local_train(self, client_id: list):
        """本地私有模型的训练"""
        if self.local_model is None:
            raise ValueError("Local model not initialized!")
        if self.extractor is None:
            raise ValueError("Need an extractor for enhanced data!")

        self.local_model.train()
        local_loader = self.dataset.get_dataloader(client_id, self.local_batch_size)
        enh_loader = self.dataset.get_enhanced_dataloader(client_id, self.local_batch_size)

        for _ in range(self.local_epochs):
            for (ori_data,target1),(enh_data,target2) in zip(local_loader,enh_loader):
                assert torch.equal(target1,target2)
                self.local_optimizer.zero_grad()
                if self.cuda:
                    ori_data,enh_data, target= ori_data.to(self.device), enh_data.to(self.device),target1.to(self.device)
                # 增强数据：(B,3,28,28) -> (B,1,28,28)
            #    enh_gray = enh_data.mean(dim=1, keepdim=True).to(self.device)
                
                out_ori = self.local_model(ori_data)
                out_enh = self.local_model(enh_data)
                loss_ori = self.local_criterion(out_ori, target)
                loss_enh = self.local_criterion(out_enh, target)
                loss = loss_ori + loss_enh
                loss.backward()
                self.local_optimizer.step()

    def local_process(self, payload, id_list, local_id_list=None):
        # Train global model
        super().local_process(payload, id_list)

        # Train local personalized model
        for client_id in local_id_list:
            self.local_train(client_id)

class PartialParameterSerialClientTrainer(SerialClientTrainer):
    """
    Client trainer that combines:
    1. Partial parameter training (EveryParameter style)
    2. Personalized federated learning with feature extractors (pFedES style)
    """
    def __init__(self, global_model, local_model, num_clients, cuda=False, device=None, 
                 logger=None, personal=False, extractor: nn.Module = None,
                 coverage_strategy='random', min_coverage=1, use_googlenet_loss=False, aux_weight=0.3) -> None:
        super().__init__(global_model, num_clients, cuda, device, personal)
        self._LOGGER = Logger() if logger is None else logger
        self.cache = []
        
        # GoogleNet loss configuration
        self.use_googlenet_loss = use_googlenet_loss
        self.aux_weight = aux_weight
        
        # Setup loss functions
        #self._setup_criteria()

        # Personalized local model
        self.extractor = extractor if extractor is not None else None
        self._local_model = deepcopy(local_model) if local_model else None
        if self._local_model and cuda:
            self._local_model = self._local_model.to(self.device)
            
        # Partial parameter training attributes
        self.coverage_strategy = coverage_strategy
        self.min_coverage = min_coverage
        self.parameter_masks = {}  # Store masks for each client
        self.parameter_coverage = {}  # Track parameter coverage across clients
        self.total_parameters = self._count_parameters()
        
        # Initialize parameter assignment
        self._initialize_parameter_assignment()
    
    def _count_parameters(self):
        """Count total trainable parameters in the global model"""
        return sum(p.numel() for p in self._model.parameters() if p.requires_grad)

    def _initialize_parameter_assignment(self):
        """Initialize parameter assignment to ensure minimum coverage"""
        # Get parameter shapes and create indices
        param_info = []
        param_idx = 0
        for name, param in self._model.named_parameters():
            if param.requires_grad:
                param_info.append({
                    'name': name,
                    'shape': param.shape,
                    'start_idx': param_idx,
                    'end_idx': param_idx + param.numel(),
                    'numel': param.numel()
                })
                param_idx += param.numel()
        
        self.param_info = param_info
        
        # Initialize coverage tracking
        for i in range(self.total_parameters):
            self.parameter_coverage[i] = []
            
        # Assign parameters to clients
        self._assign_parameters_to_clients()

    def _assign_parameters_to_clients(self):
        """Assign parameters to clients ensuring minimum coverage"""
        if self.coverage_strategy == 'random':
            self._random_parameter_assignment()
        elif self.coverage_strategy == 'block':
            self._block_parameter_assignment()
        elif self.coverage_strategy == 'layer_wise':
            self._layer_wise_assignment()
        else:
            raise ValueError(f"Unknown coverage strategy: {self.coverage_strategy}")
            
        # Ensure minimum coverage
        self._ensure_minimum_coverage()

    def _random_parameter_assignment(self):
        """Randomly assign parameters to clients"""
        # Each client gets a random subset of parameters
        for client_id in range(self.num_clients):
            # Random sampling of parameters (e.g., 70% of total parameters)
            num_params_per_client = int(0.7 * self.total_parameters)
            selected_params = np.random.choice(
                self.total_parameters, 
                size=num_params_per_client, 
                replace=False
            )
            
            # Create mask
            mask = torch.zeros(self.total_parameters, dtype=torch.bool)
            mask[selected_params] = True
            self.parameter_masks[client_id] = mask
            
            # Update coverage tracking
            for param_idx in selected_params:
                self.parameter_coverage[param_idx].append(client_id)

    def _block_parameter_assignment(self):
        """Assign parameters in blocks to clients"""
        block_size = self.total_parameters // self.num_clients
        
        for client_id in range(self.num_clients):
            start_idx = client_id * block_size
            end_idx = min((client_id + 1) * block_size, self.total_parameters)
            
            # Add some overlap to ensure coverage
            overlap = block_size // 4
            start_idx = max(0, start_idx - overlap)
            end_idx = min(self.total_parameters, end_idx + overlap)
            
            mask = torch.zeros(self.total_parameters, dtype=torch.bool)
            mask[start_idx:end_idx] = True
            self.parameter_masks[client_id] = mask
            
            # Update coverage tracking
            for param_idx in range(start_idx, end_idx):
                self.parameter_coverage[param_idx].append(client_id)

    def _layer_wise_assignment(self):
        """Assign parameters layer-wise to clients"""
        layers_per_client = max(1, len(self.param_info) // self.num_clients)
        
        for client_id in range(self.num_clients):
            start_layer = client_id * layers_per_client
            end_layer = min((client_id + 1) * layers_per_client, len(self.param_info))
            
            mask = torch.zeros(self.total_parameters, dtype=torch.bool)
            
            for layer_idx in range(start_layer, end_layer):
                layer_info = self.param_info[layer_idx]
                mask[layer_info['start_idx']:layer_info['end_idx']] = True
                
                # Update coverage tracking
                for param_idx in range(layer_info['start_idx'], layer_info['end_idx']):
                    self.parameter_coverage[param_idx].append(client_id)
            
            self.parameter_masks[client_id] = mask

    def _ensure_minimum_coverage(self):
        """Ensure each parameter is covered by at least min_coverage clients"""
        for param_idx in range(self.total_parameters):
            current_coverage = len(self.parameter_coverage[param_idx])
            
            if current_coverage < self.min_coverage:
                # Randomly assign this parameter to more clients
                available_clients = [
                    c for c in range(self.num_clients) 
                    if c not in self.parameter_coverage[param_idx]
                ]
                
                needed_coverage = self.min_coverage - current_coverage
                additional_clients = np.random.choice(
                    available_clients, 
                    size=min(needed_coverage, len(available_clients)), 
                    replace=False
                )
                
                for client_id in additional_clients:
                    self.parameter_masks[client_id][param_idx] = True
                    self.parameter_coverage[param_idx].append(client_id)

    def get_parameter_mask(self, client_id):
        """Get parameter mask for a specific client"""
        return self.parameter_masks.get(client_id, torch.ones(self.total_parameters, dtype=torch.bool))

    def apply_parameter_mask(self, model_params, mask):
        """Apply parameter mask to model parameters"""
        masked_params = []
        param_idx = 0
        
        for param in model_params:
            param_size = param.numel()
            param_mask = mask[param_idx:param_idx + param_size].reshape(param.shape)
            
            # Only keep parameters where mask is True
            masked_param = param * param_mask.to(param.device)
            masked_params.append(masked_param)
            param_idx += param_size
            
        return masked_params

    def setup_dataset(self, dataset):
        self.dataset = dataset
    
    def setup_optim(self, epochs, batch_size, lr):
        """Set up global model optimization"""
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.global_optimizer = torch.optim.SGD(self._model.parameters(), lr)
        self.global_criterion = GoogleNetLoss(aux_weight=self.aux_weight)

    def setup_optim_local(self, epochs, batch_size, lr):
        """Set up local model optimization"""
        self.local_epochs = epochs
        self.local_batch_size = batch_size
        self.local_lr = lr
        self.local_optimizer = torch.optim.SGD(self._local_model.parameters(), self.local_lr)
        self.local_criterion = torch.nn.CrossEntropyLoss()
    
    @property
    def local_model(self) -> torch.nn.Module:
        """Get local personalized model"""
        return self._local_model

    @property
    def uplink_package(self):
        """Return packages for uploading to server"""
        package = deepcopy(self.cache)
        self.cache = []
        return package

    def train_global_with_partial_params(self, model_parameters, train_loader, client_id):
        """Train global model with partial parameters"""
        # Set global model parameters
        self.set_model(model_parameters)
        self._model.train()
        
        # Get parameter mask for this client
        param_mask = self.get_parameter_mask(client_id)
        
        for _ in range(self.epochs):
            for data, target in train_loader:
                if self.cuda:
                    data = data.cuda(self.device)
                    target = target.cuda(self.device)

                self.global_optimizer.zero_grad()
                output = self.model(data)
                loss = self.global_criterion(output, target)
                loss.backward()
                
                # Apply parameter mask to gradients
                param_idx = 0
                for param in self._model.parameters():
                    if param.grad is not None:
                        param_size = param.numel()
                        grad_mask = param_mask[param_idx:param_idx + param_size].reshape(param.shape)
                        param.grad = param.grad * grad_mask.to(param.device)
                        param_idx += param_size
                
                self.global_optimizer.step()
        
        return [self.model_parameters]

    def local_train_personalized(self, client_id):
        """Train personalized local model with enhanced features"""
        if self.local_model is None:
            raise ValueError("Local model not initialized!")
        if self.extractor is None:
            raise ValueError("Need an extractor for enhanced data!")

        self.local_model.train()
        local_loader = self.dataset.get_dataloader(client_id, self.local_batch_size)
        enh_loader = self.dataset.get_enhanced_dataloader(client_id, self.local_batch_size)

        for _ in range(self.local_epochs):
            for (ori_data, target1), (enh_data, target2) in zip(local_loader, enh_loader):
                assert torch.equal(target1, target2)
                
                self.local_optimizer.zero_grad()
                if self.cuda:
                    ori_data = ori_data.to(self.device)
                    enh_data = enh_data.to(self.device)
                    target = target1.to(self.device)
                
                # Forward pass on both original and enhanced data
                out_ori = self.local_model(ori_data)
                out_enh = self.local_model(enh_data)
                
                # Compute weighted loss (similar to pFedES paper)
                loss_ori = self.local_criterion(out_ori, target)
                loss_enh = self.local_criterion(out_enh, target)
                
                # Weighted combination (you can adjust these weights)
                mu = 0.5  # Weight for enhanced data
                loss = (1 - mu) * loss_ori + mu * loss_enh
                
                loss.backward()
                self.local_optimizer.step()
  

    def local_process(self, payload, id_list, local_id_list=None):
        """Main training process combining global and local training"""
        model_parameters = payload[0]
        
        # Train global model with partial parameters for each client
        for client_id in (progress_bar := tqdm(id_list)):
            progress_bar.set_description(f"Training global model on client {client_id}", refresh=True)
            
            # Get data loader for this client
            data_loader = self.dataset.get_dataloader(client_id, self.batch_size)
            
            # Train global model with partial parameters
            pack = self.train_global_with_partial_params(model_parameters, data_loader, client_id)
            self.cache.append(pack)
        
        # Train personalized local models
        if local_id_list is not None:
            for client_id in local_id_list:
                self.local_train_personalized(client_id)

    def get_coverage_statistics(self):
        """Get statistics about parameter coverage"""
        coverage_counts = [len(self.parameter_coverage[i]) for i in range(self.total_parameters)]
        min_coverage = min(coverage_counts)
        max_coverage = max(coverage_counts)
        avg_coverage = np.mean(coverage_counts)
        
        return {
            'min_coverage': min_coverage,
            'max_coverage': max_coverage,
            'avg_coverage': avg_coverage,
            'coverage_distribution': coverage_counts
        }

    def update_parameter_assignment(self, round_num=None):
        """Dynamically update parameter assignment (optional)"""
        if round_num is not None and round_num % 10 == 0:  # Every 10 rounds
            # Re-randomize parameter assignment
            self.parameter_coverage = {i: [] for i in range(self.total_parameters)}
            self._assign_parameters_to_clients()
            self._LOGGER.info(f"Updated parameter assignment at round {round_num}")


import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from copy import deepcopy
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import GoogLeNet_Weights
from torch.utils.data import Dataset, DataLoader

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

_to_google = transforms.Compose([
    # base 若输出是 1x28x28 的 Tensor：扩为 3 通道
    transforms.Lambda(lambda t: t.repeat(3,1,1) if (t.ndim==3 and t.size(0)==1) else t),
    transforms.Resize(224),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# _to_google_cifar10 = transforms.Compose([
#     transforms.Resize(224)
#     # transforms.RandomCrop(224),
#     # transforms.RandomHorizontalFlip(),
#     # transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)) 
# ])

# _to_google_cifar10 = transforms.Compose([
#     transforms.Resize(256),  
#     transforms.CenterCrop(224),  
#     transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
# ])

class _PostTransformDataset(Dataset):
    def __init__(self, base, transform):
        self.base, self.transform = base, transform
    def __len__(self): 
        return len(self.base)
    def __getitem__(self, i):
        x, y = self.base[i]          # 期望 base 返回 Tensor [C,H,W]
        return self.transform(x), y

# ========== SharedLoRAModule ==========
class SharedLoRAModule(nn.Module):
    """
    在指定层注入 LoRA：
      - linear: A [in,r], B [r,out]
      - conv2d: A 1x1 conv (in->r), B kxk conv (r->out, stride/pad/dilation 遵循原层)
    forward 时返回：原层输出 + (alpha/rank)*LoRA 适配输出
    """
    def __init__(self, model: nn.Module, rank: int, alpha: float,
                 target_layer_names: List[str], device: torch.device):
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.device = device
        self.target_layers = nn.ModuleDict()

        base = model.module if isinstance(model, nn.DataParallel) else model
        name_to_module = dict(base.named_modules())

        for name in target_layer_names:
            m = name_to_module.get(name, None)
            if m is None:
                continue

            safe_name = name.replace('.', '_')
            lp = nn.Module()

            if isinstance(m, nn.Linear):
                lp.layer_type = "linear"
                in_features, out_features = m.in_features, m.out_features
                # factorized A/B
                lp.lora_A = nn.Parameter(torch.randn(in_features, self.rank, device=device) * 0.02)
                lp.lora_B = nn.Parameter(torch.zeros(self.rank, out_features, device=device))
                # 缓存原权重做“绕过”
                lp.original_weight = nn.Parameter(m.weight.data.clone().to(device), requires_grad=False)
                if m.bias is not None:
                    lp.original_bias = nn.Parameter(m.bias.data.clone().to(device), requires_grad=False)
                # 冻结原层
                m.weight.requires_grad = False
                if m.bias is not None:
                    m.bias.requires_grad = False

            elif isinstance(m, nn.Conv2d):
                lp.layer_type = "conv2d"
                in_ch, out_ch = m.in_channels, m.out_channels
                kH, kW = m.kernel_size
                # A: 1x1 conv (in->rank), B: kxk conv (rank->out)
                lp.lora_A = nn.Conv2d(in_ch, self.rank, kernel_size=1, bias=False).to(device)
                lp.lora_B = nn.Conv2d(
                    self.rank, out_ch, kernel_size=(kH, kW),
                    stride=m.stride, padding=m.padding, dilation=m.dilation,
                    bias=False
                ).to(device)
                nn.init.kaiming_uniform_(lp.lora_A.weight, a=math.sqrt(5))
                nn.init.zeros_(lp.lora_B.weight)
                # 缓存原 forward（不复制权重，直接复用原层计算）
                lp.original_forward = m.forward
                # 冻结原层参数
                for p in m.parameters():
                    p.requires_grad = False
            else:
                continue

            self.target_layers[safe_name] = lp

        self.to(self.device)

    @staticmethod
    def _strip_module_prefix(layer_name: str) -> str:
        return layer_name[7:] if layer_name.startswith("module.") else layer_name

    def forward(self, x, layer_name: str, module: nn.Module):
        base_name = self._strip_module_prefix(layer_name)
        safe_name = base_name.replace('.', '_')
        if safe_name not in self.target_layers:
            return module(x)

        lp = self.target_layers[safe_name]
        scale = self.alpha / self.rank
        # scale = 1

        if lp.layer_type == "linear":
            y = F.linear(x, lp.original_weight, getattr(lp, 'original_bias', None))
            lora_adapt = (x @ lp.lora_A) @ lp.lora_B
            return y + scale * lora_adapt

        elif lp.layer_type == "conv2d":
            y = lp.original_forward(x)
            adapt = lp.lora_B(lp.lora_A(x))
            return y + scale * adapt

        else:
            return module(x)

    @torch.no_grad()
    def get_lora_params(self, strategy: str = "factorized") -> Dict[str, Dict[str, torch.Tensor]]:
        """
        返回每一层的 LoRA 参数：
          - factorized:  linear -> {'A':[in,r], 'B':[r,out]}
                         conv   -> {'A':[r,in,1,1], 'B':[out,r,kH,kW]}
          - product:     linear -> {'AB':[in,out]}
                         conv   -> {'AB':[out,in,kH,kW]}
        """
        params = {}
        for safe_name, lp in self.target_layers.items():
            if lp.layer_type == "linear":
                if strategy == "factorized":
                    params[safe_name] = {
                        'A': lp.lora_A.detach().cpu().clone(),
                        'B': lp.lora_B.detach().cpu().clone()
                    }
                else:  # product
                    AB = (lp.lora_A @ lp.lora_B).detach().cpu().clone()  # [in,out]
                    params[safe_name] = {'AB': AB}
            else:  # conv2d
                A_w = lp.lora_A.weight.detach().cpu().clone()  # [r,in,1,1]
                B_w = lp.lora_B.weight.detach().cpu().clone()  # [out,r,kH,kW]
                if strategy == "factorized":
                    params[safe_name] = {'A': A_w, 'B': B_w}
                else:
                    # ΔW[o,in,kh,kw] = sum_r B[o,r,kh,kw] * A[r,in,0,0]
                    A_w = A_w.to(B_w.device)  # 确保同设备
                    AB = (B_w.unsqueeze(2) * A_w.unsqueeze(0)).sum(dim=1).contiguous()
                    # AB = torch.einsum('orxy,ri11->oixy', B_w, A_w).contiguous()  # [out,in,kH,kW]
                    params[safe_name] = {'AB': AB}
        return params

    @torch.no_grad()
    def load_lora_params(self, params_dict: Dict[str, Dict[str, torch.Tensor]]):
        """
        从 server 下发的 {'A','B'} 或 {'AB'} 恢复到本地 A/B。
        'AB' 情况下对 linear/conv 进行 SVD 低秩近似并回填到 rank。
        """
        for original_name, layer_params in params_dict.items():
            safe_name = original_name.replace('.', '_')
            if safe_name not in self.target_layers:
                continue
            tl = self.target_layers[safe_name]

            if 'A' in layer_params and 'B' in layer_params:
                if tl.layer_type == "linear":
                    tl.lora_A.copy_(layer_params['A'].to(tl.lora_A.device, dtype=tl.lora_A.dtype))
                    tl.lora_B.copy_(layer_params['B'].to(tl.lora_B.device, dtype=tl.lora_B.dtype))
                else:

                    tl.lora_A.weight.copy_(layer_params['A'].to(tl.lora_A.weight.device,
                                                                dtype=tl.lora_A.weight.dtype))
                    tl.lora_B.weight.copy_(layer_params['B'].to(tl.lora_B.weight.device,
                                                                dtype=tl.lora_B.weight.dtype))
                continue

            if 'AB' in layer_params:
                AB = layer_params['AB']
                if tl.layer_type == "linear":
                    # AB: [in,out]
                    AB = AB.t().contiguous()
                    U, S, Vh = torch.linalg.svd(AB, full_matrices=False)  # U:[in,r], Vh:[r,out]
                    r_eff = min(self.rank, S.shape[0])
                    Sr = S[:r_eff].sqrt()
                    A_approx = U[:, :r_eff] * Sr                    # [in,r]
                    B_approx = (Sr.unsqueeze(1) * Vh[:r_eff, :])    # [r,out]
                    tl.lora_A.zero_(); tl.lora_B.zero_()
                    tl.lora_A[:, :r_eff].copy_(A_approx.to(tl.lora_A.device, dtype=tl.lora_A.dtype))
                    tl.lora_B[:r_eff, :].copy_(B_approx.to(tl.lora_B.device, dtype=tl.lora_B.dtype))

                else:
                    # conv: AB [out,in,kH,kW] -> 展平为 [M,N]，SVD，回填到 B( out,r,kH,kW ) 与 A( r,in,1,1 )
                    out_c, in_c, kH, kW = AB.shape
                    M, N = out_c * kH * kW, in_c
                    AB_flat = AB.permute(0,2,3,1).reshape(M, N)  # [M,N]
                    U, S, Vh = torch.linalg.svd(AB_flat, full_matrices=False)  # U:[M,r], Vh:[r,N]
                    r_eff = min(self.rank, S.shape[0])
                    Ur  = U[:, :r_eff]                  # [M,r]
                    Vhr = Vh[:r_eff, :]                 # [r,N]
                    Sr  = S[:r_eff].sqrt()              # [r]
                    B_flat = (Ur * Sr)                  # [M,r]
                    A_mat  = (Sr.unsqueeze(1) * Vhr)    # [r,N]

                    B_w = B_flat.reshape(out_c, kH, kW, r_eff).permute(0,3,1,2).contiguous()  # [out,r,kH,kW]
                    A_w = A_mat.reshape(r_eff, in_c, 1, 1).contiguous()                       # [r,in,1,1]

                    tl.lora_A.weight.zero_(); tl.lora_B.weight.zero_()
                    tl.lora_A.weight[:r_eff, :, :, :].copy_(A_w.to(tl.lora_A.weight.device,
                                                                   dtype=tl.lora_A.weight.dtype))
                    tl.lora_B.weight[:, :r_eff, :, :].copy_(B_w.to(tl.lora_B.weight.device,
                                                                   dtype=tl.lora_B.weight.dtype))

from copy import deepcopy
from typing import Dict
import torch
import torch.nn as nn
from tqdm import tqdm

def _base(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model

def client_load_from_server(model: nn.Module, server_state: Dict[str, torch.Tensor]):
    if not server_state:
        return
    _base(model).load_state_dict(server_state, strict=False)

def client_export_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in _base(model).state_dict().items()}

# ========== ModelSerialClientTrainer ==========
class ModelSerialClientTrainer(SerialClientTrainer):
    """
    直接模型联邦微调版本（不使用 LoRA）。
    - 服务器下发: 完整 state_dict (dict[str, Tensor])
    - 客户端训练: 直接微调 self._model 的所有可训练参数
    - 客户端上行: 完整 state_dict (在 CPU 上)
    """
    def __init__(self, global_model, local_model, num_clients,
                 cuda=False, device=None, logger=None, personal=False,
                 extractor: nn.Module = None,
                 use_googlenet_loss=False, aux_weight=0.3) -> None:
        super().__init__(global_model, num_clients, cuda, device, personal)

        # 基本配置
        self._LOGGER = Logger() if logger is None else logger
        self.cache = []
        self.current_round = 0
        self.use_googlenet_loss = use_googlenet_loss
        self.aux_weight = aux_weight

        # 个性化/增强（保留）
        self.extractor = extractor if extractor is not None else None
        self._local_model_template = deepcopy(local_model.module) if isinstance(local_model, nn.DataParallel) else deepcopy(local_model)
        self._client_local_models = {}
        if self._local_model_template and cuda:
            self._local_model_template = self._local_model_template.to(self.device)

        # 损失（全局/个性化）
        self.global_criterion = GoogleNetLoss(aux_weight=self.aux_weight) if self.use_googlenet_loss else torch.nn.CrossEntropyLoss()
        self.local_criterion = torch.nn.CrossEntropyLoss()

        # 训练超参（由 setup_optim / setup_optim_local 设置）
        self.epochs = 1
        self.batch_size = 32
        self.lr = 1e-3
        self.local_epochs = 1
        self.local_batch_size = 32
        self.local_lr = 1e-3

    # ---------- 数据与优化器配置 ----------
    def setup_dataset(self, dataset):
        self.dataset = dataset

    def setup_optim(self, epochs, batch_size, lr):
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.global_criterion = GoogleNetLoss(aux_weight=self.aux_weight) if self.use_googlenet_loss else torch.nn.CrossEntropyLoss()

    def setup_optim_local(self, epochs, batch_size, lr):
        self.local_epochs = int(epochs)
        self.local_batch_size = int(batch_size)
        self.local_lr = float(lr)
        self.local_criterion = torch.nn.CrossEntropyLoss()

    # ---------- 全局（共享模型）训练：直接微调 ----------
    def train_global_finetune(self, train_loader):
        """对 self._model 全参数做微调，并返回新的 state_dict（CPU）"""
        self._model.train()
        params = [p for p in self._model.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("No trainable parameters found for fine-tuning.")
        optimizer = torch.optim.Adam(params, lr=self.lr, weight_decay=1e-4)

        for _ in range(self.epochs):
            for data, target in train_loader:
                if self.cuda:
                    data = data.to(self.device, non_blocking=True)
                    target = target.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                out = self._model(data)

                # GoogLeNet 兼容：可能为 (main, aux1, aux2)
                if self.use_googlenet_loss:
                    loss = self.global_criterion(out, target)
                else:
                    logits = out[0] if isinstance(out, (list, tuple)) else out
                    loss = self.global_criterion(logits, target)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                optimizer.step()

        return client_export_state(self._model)

    # ---------- 个性化本地模型（保留原结构） ----------
    @property
    def local_model(self) -> torch.nn.Module:
        return self._local_model_template

    def get_or_create_local_model(self, client_id: int):
        assert self._local_model_template is not None, "Local model template not set"
        if client_id not in self._client_local_models:
            m = deepcopy(self._local_model_template)
            if self.cuda:
                m = m.to(self.device)
            self._client_local_models[client_id] = m
        return self._client_local_models[client_id]

    def local_train_personalized(self, client_id, gen_ori, gen_enh):
        """个性化本地模型训练（与全局模型解耦）"""
        local_model = self.get_or_create_local_model(client_id)
        local_model.train()

        local_loader = self.dataset.get_dataloader(
            client_id, self.local_batch_size, type="train",
            shuffle=True, generator=gen_ori
        )
        enh_loader = self.dataset.get_enhanced_dataloader(
            client_id, self.local_batch_size, type="train",
            shuffle=True, generator=gen_enh
        )
        local_optimizer = torch.optim.Adam(local_model.parameters(), lr=self.local_lr, weight_decay=1e-2)
        mu = 0.3

        for _ in range(self.local_epochs):
            for (ori_data, target1), (enh_data, target2) in zip(local_loader, enh_loader):
                # 若你确认二者恒等，可改回断言
                # assert torch.equal(target1, target2)
                target = target1
                if self.cuda:
                    ori_data = ori_data.to(self.device, non_blocking=True)
                    enh_data = enh_data.to(self.device, non_blocking=True)
                    target = target.to(self.device, non_blocking=True)

                local_optimizer.zero_grad(set_to_none=True)
                out_ori = local_model(ori_data)
                out_enh = local_model(enh_data)

                if isinstance(out_ori, (list, tuple)): out_ori = out_ori[0]
                if isinstance(out_enh, (list, tuple)): out_enh = out_enh[0]

                loss_ori = self.local_criterion(out_ori, target)
                loss_enh = self.local_criterion(out_enh, target)
                loss = (1 - mu) * loss_ori + mu * loss_enh
                loss.backward()
                local_optimizer.step()

    # ---------- 上行打包 ----------
    @property
    def uplink_package(self):
        package = deepcopy(self.cache)
        self.cache = []
        return package

    # ---------- 客户端主流程 ----------
    def local_process(self, payload, id_list, local_id_list=None):
        """
        payload: 服务器下发的模型参数（state_dict），或 list/tuple 包含 state_dict 的第0个元素
        id_list: 参与“共享模型训练”的客户端 ID 列表
        local_id_list: 参与个性化训练的客户端 ID 列表（可选）
        """
        self.current_round += 1
        serialized = payload[0]  # 这是 Tensor
        SerializationTool.deserialize_model(self._model, serialized)

        # 2) 逐客户端进行“共享模型”微调
        for client_id in (pbar := tqdm(id_list, desc="Global Fine-tune")):
            pbar.set_description(f"Training Client {client_id} (Full FT)")

            # 准备数据
            base_seed = int(self.current_round) * 1_000_000 + int(client_id)
            gen = torch.Generator(device="cpu").manual_seed(base_seed + 123)
            data_loader = self.dataset.get_dataloader(
                client_id, self.batch_size, type="train", shuffle=True, generator=gen
            )
            # GoogLeNet 专用视图（3x224x224 + ImageNet 归一化）
            # google_loader = DataLoader(
            #     _PostTransformDataset(data_loader.dataset, _to_google_cifar10),
            #     batch_size=data_loader.batch_size,
            #     shuffle=True,
            #     num_workers=getattr(data_loader, "num_workers", 4),
            #     pin_memory=getattr(data_loader, "pin_memory", True),
            #     generator=gen,
            # )
            # 训练并缓存上行
            updated_state = self.train_global_finetune(data_loader)
            serialized = SerializationTool.serialize_model(self._model)
            self.cache.append([serialized])  
            # self.cache.append(updated_state)

        # 3) 可选的“个性化训练”
        if local_id_list is not None:
            for client_id in tqdm(local_id_list, desc="Personalized Training"):
                base_seed = int(self.current_round) * 1_000_000 + int(client_id)
                gen_ori = torch.Generator(device="cpu").manual_seed(base_seed + 123)
                gen_enh = torch.Generator(device="cpu").manual_seed(base_seed + 123)
                self.local_train_personalized(client_id, gen_ori, gen_enh)



# ========== LoRASerialClientTrainer ==========
class LoRASerialClientTrainer:
    """
    只展示与你提供的逻辑相关的关键部分；与外部 FedLab/日志等解耦。
    - 目标层：fc + inception3/4/5 下的 Conv2d（可按需调整）
    - GoogLeNet：请确保在外部构造完模型后设置 base.transform_input=False
    """
    def __init__(self, global_model: nn.Module, local_model: nn.Module,
                 num_clients: int, cuda=False, device=None,
                 logger=None, personal=True, extractor: nn.Module = None,
                 min_rank=2, max_rank=16, lora_alpha=16,
                 param_strategy="product", use_googlenet_loss=False, aux_weight=0.3,
                 use_enhanced_local=True):
        self._model = global_model
        self._local_model_template = deepcopy(local_model.module) if isinstance(local_model, nn.DataParallel) else deepcopy(local_model)

        self.cuda = cuda
        self.device = device if device is not None else torch.device("cuda" if cuda and torch.cuda.is_available() else "cpu")
        if isinstance(self._model, nn.DataParallel):
            self._model = self._model
        else:
            self._model = self._model.to(self.device)

        base = self._model.module if isinstance(self._model, nn.DataParallel) else self._model
        try:
            base.transform_input = False
        except Exception:
            pass

        # 选择目标层：fc + backbone 末端的 conv2d。
        # extractor.sync_from_teacher() 只同步 backbone；如果 LoRA 只挂 fc，
        # 特征提取器几乎不会得到有效更新。
        self.target_layer_names = []
        for name, m in base.named_modules():
            if isinstance(m, nn.Linear) and ("fc" in name):
                self.target_layer_names.append(name)
            # elif isinstance(m, nn.Conv2d) and any(s in name for s in ["inception5"]):
            #     self.target_layer_names.append(name)

            elif isinstance(m, nn.Conv2d) and ("inception4e" in name or "inception5" in name):
                self.target_layer_names.append(name)

        self._target_layer_names_set = set(self.target_layer_names) | set([f"module.{n}" for n in self.target_layer_names])

        # 冻结golbal model参数
        for m in base.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.train()
                # m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)

        # for n, p in base.named_parameters():
        #     if ("fc" in n) or ("aux1.fc2" in n) or ("aux2.fc2" in n):
        #         p.requires_grad_(False)

        self.num_clients = int(num_clients)
        self.current_round = 0
        self.client_ranks: Dict[int, int] = {}
        self.client_shared_lora: Dict[int, SharedLoRAModule] = {}
        self.client_resources = {}

        self.min_rank = int(min_rank)
        self.max_rank = int(max_rank)
        self.lora_alpha = float(lora_alpha)
        self.param_strategy = str(param_strategy)

        self.use_googlenet_loss = use_googlenet_loss
        self.aux_weight = float(aux_weight)
        self.use_enhanced_local = bool(use_enhanced_local)
        self.global_criterion = GoogleNetLoss(aux_weight=self.aux_weight)

        self.cache = []  # 上传包缓存
        self.dataset = None

        # 本地个性化
        self.local_criterion = nn.CrossEntropyLoss()

    # ---------- 数据集关联 ----------
    def setup_dataset(self, dataset):
        self.dataset = dataset

    def setup_optim(self, epochs, batch_size, lr):
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.global_criterion = GoogleNetLoss(aux_weight=self.aux_weight)

    def setup_optim_local(self, epochs, batch_size, lr):
        self.local_epochs = int(epochs)
        self.local_batch_size = int(batch_size)
        self.local_lr = float(lr)
        self.local_criterion = nn.CrossEntropyLoss()

    # ---------- LoRA 生命周期 ----------
    # def assign_client_rank(self, client_id: int):
    #     min_res, max_res = 1, 5
    #     compute_resource = self.client_resources.get(client_id, 3)
    #     norm = (compute_resource - min_res) / (max_res - min_res)
    #     rank = int(round(self.min_rank + norm * (self.max_rank - self.min_rank)))
    #     rank = max(self.min_rank, min(self.max_rank, rank))
    #     self.client_ranks[client_id] = rank
    #     return rank


    def assign_client_rank(self, client_id: int):
        res_values = list(self.client_resources.values())
        min_res = min(res_values)
        max_res = max(res_values)
        compute_resource = self.client_resources.get(
            client_id, (min_res + max_res) / 2
        )
        if max_res > min_res:
            norm = (compute_resource - min_res) / (max_res - min_res)
        else:
            norm = 0.5  
        rank = int(round(
            self.min_rank + norm * (self.max_rank - self.min_rank)
        ))
        rank = max(self.min_rank, min(self.max_rank, rank))

        self.client_ranks[client_id] = rank
        return rank


    def activate_lora_for_client(self, client_id: int):
        rank = self.client_ranks.get(client_id, self.min_rank)
        base_model = self._model.module if isinstance(self._model, nn.DataParallel) else self._model
        shared_lora = SharedLoRAModule(base_model, rank, self.lora_alpha, self.target_layer_names, self.device)
        shared_lora.to(self.device)
        shared_lora.current_round = self.current_round
        self.client_shared_lora[client_id] = shared_lora

    def load_lora_parameters(self, params_dict, client_id: int):
        if client_id not in self.client_shared_lora:
            self.activate_lora_for_client(client_id)
        else:
            self.client_shared_lora[client_id].load_lora_params(params_dict)

    # ---------- 用 LoRA 包裹 forward ----------
    def forward_with_lora(self, x, client_id: int):
        shared_lora = self.client_shared_lora[client_id]
        original_forwards = {}

        for name, module in self._model.named_modules():
            if name in self._target_layer_names_set and isinstance(module, (nn.Linear, nn.Conv2d)):
                original_forwards[name] = module.forward
        for name, module in self._model.named_modules():
            if name in self._target_layer_names_set and isinstance(module, (nn.Linear, nn.Conv2d)):
                module.forward = lambda inp, name=name, module=module: shared_lora(inp, name, module)
        out = self._model(x)
        
        for name, module in self._model.named_modules():
            if name in original_forwards:
                module.forward = original_forwards[name]
        return out

    # ---------- 全局（GoogLeNet）训练 ----------
    def train_global_with_lora(self, server_lora, train_loader: DataLoader, client_id: int):
        sl = self.client_shared_lora[client_id]
        # LoRA 参数
        lora_params = [p for p in sl.parameters() if p.requires_grad]

        optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": self.lr, "weight_decay": 1e-4, "betas":(0.9, 0.999)}
        ])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
        criterion = self.global_criterion
        self._model.train()
        sl.train()
        for _ in range(self.epochs):
            for data, target in train_loader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                out = self.forward_with_lora(data, client_id)
                loss = criterion(out, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params, 2.0)
                optimizer.step()
            scheduler.step()

        # 上传 product（AB）
        scaled = sl.get_lora_params(strategy=self.param_strategy)  
        return scaled

    # ---------- 本地（LeNet）个性化 ----------
    @property
    def local_model(self) -> nn.Module:
        return self._local_model_template

    def get_or_create_local_model(self, client_id: int):
        if not hasattr(self, "_client_local_models"):
            self._client_local_models = {}
        if client_id not in self._client_local_models:
            m = deepcopy(self._local_model_template)
            m = m.to(self.device) if self.cuda else m
            self._client_local_models[client_id] = m
        return self._client_local_models[client_id]

    def local_train_personalized(self, client_id, gen_ori, gen_enh):
        local_model = self.get_or_create_local_model(client_id)
        local_model.train()

        local_optimizer = torch.optim.Adam(
            local_model.parameters(),
            lr=self.local_lr,
            weight_decay=1e-4
        )
        local_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            local_optimizer, T_max=200
        )

        local_loader = self.dataset.get_dataloader(
            client_id, self.local_batch_size,
            type="train_personal", shuffle=True, generator=gen_ori
        )
        # 保存初始全局参数
        init_params = {
            k: v.detach().clone()
            for k, v in local_model.state_dict().items()
        }

        # ===== 本地训练 =====
        if self.use_enhanced_local:
            enh_loader = self.dataset.get_enhanced_dataloader(
                client_id, self.local_batch_size,
                type="train_personal", shuffle=True, generator=gen_enh
            )

            for _ in range(self.local_epochs):
                for (ori_data, target1), (enh_data, target2) in zip(local_loader, enh_loader):
                    assert torch.equal(target1, target2)

                    if self.cuda:
                        ori_data = ori_data.to(self.device)
                        enh_data = enh_data.to(self.device)
                        target = target1.to(self.device)
                    else:
                        target = target1

                    local_optimizer.zero_grad()

                    out_ori = local_model(ori_data)
                    out_enh = local_model(enh_data)

                    loss_ori = self.local_criterion(out_ori, target)
                    loss_enh = self.local_criterion(out_enh, target)

                    mu = 0.5
                    loss = (1 - mu) * loss_ori + mu * loss_enh

                    loss.backward()
                    local_optimizer.step()

                local_scheduler.step()
        else:
            for _ in range(self.local_epochs):
                for ori_data, target in local_loader:
                    if self.cuda:
                        ori_data = ori_data.to(self.device)
                        target = target.to(self.device)

                    local_optimizer.zero_grad()
                    out_ori = local_model(ori_data)
                    loss = self.local_criterion(out_ori, target)
                    loss.backward()
                    local_optimizer.step()

                local_scheduler.step()

        # ===== 训练结束后再算 ΔW =====
        delta_sq = 0.0
        for k, v in local_model.state_dict().items():
            delta = v.detach() - init_params[k]
            delta_sq += (delta ** 2).sum().item()

        return delta_sq

    @property
    def uplink_package(self):
        package = deepcopy(self.cache)
        self.cache = []
        return package

    def local_process(self, payload, id_list, local_id_list=None):
        self.current_round += 1
        server_lora = payload[0] if isinstance(payload, (list, tuple)) else payload
        if server_lora is None:
            server_lora = {}

        for client_id in (progress_bar := tqdm(id_list)):
            rank = self.client_ranks.get(client_id) or self.assign_client_rank(client_id)
            progress_bar.set_description(f"Training Client {client_id} (Rank={rank})")
            self.load_lora_parameters(server_lora, client_id)

            base_seed = int(self.current_round) * 1_000_000 + int(client_id)
            gen_glo = torch.Generator(device="cpu").manual_seed(base_seed + 123)

            data_loader = self.dataset.get_dataloader(
                client_id, self.batch_size, type="train_global", shuffle=False, generator=gen_glo
            )
            # google_loader = DataLoader(
            #     _PostTransformDataset(data_loader.dataset, _to_google_cifar10),
            #     batch_size=data_loader.batch_size,
            #     shuffle=True,
            #     num_workers=getattr(data_loader, "num_workers", 4),
            #     pin_memory=getattr(data_loader, "pin_memory", True),
            #     generator=gen_glo,
            # )

            updated_params = self.train_global_with_lora(server_lora, data_loader, client_id)
            self.cache.append(updated_params)

        client_grad_norms = np.zeros(self.num_clients, dtype=np.float32)
        if local_id_list is not None:
            client_grad_norms = self.train_personalized_clients(local_id_list)
        return client_grad_norms

    def train_personalized_clients(self, local_id_list):
        client_grad_norms = np.zeros(self.num_clients, dtype=np.float32)
        for client_id in tqdm(local_id_list, desc="Personalized Training"):
            base_seed = int(self.current_round) * 1_000_000 + int(client_id)
            gen_ori = torch.Generator(device="cpu").manual_seed(base_seed + 123)
            gen_enh = torch.Generator(device="cpu").manual_seed(base_seed + 123)
            grad_norm_sq_total = self.local_train_personalized(client_id, gen_ori, gen_enh)
            client_grad_norms[int(client_id)] = grad_norm_sq_total
        return client_grad_norms
   
    # def train_single_lora_debug(self, client_id: int, train_loader, test_loader, epochs: int = 10, lr: float = 3e-3):
    #     if client_id not in self.client_shared_lora:
    #         base_model = deepcopy(self._model)  
    #         rank = self.client_ranks.get(client_id) or self.assign_client_rank(client_id)  # 每个客户端不同的秩
    #         lora_model = SharedLoRAModule(
    #             base_model,
    #             rank,
    #             self.lora_alpha,
    #             self.target_layer_names,
    #             self.device
    #         )
    #         self.client_shared_lora[client_id] = lora_model

    #     base = self._model.module if isinstance(self._model, nn.DataParallel) else self._model
    #     base.eval()

    #     for p in base.parameters():
    #         p.requires_grad_(False)
    #     sl = self.client_shared_lora[client_id]
    #     sl.to(self.device).train()

    #     # LoRA 参数
    #     lora_params = [p for p in sl.parameters() if p.requires_grad]
    #     print(f"[DEBUG] Client {client_id} 可训练 LoRA 参数数量: {sum(p.numel() for p in lora_params)}")

    #     # 优化器 & 学习率策略
    #     optimizer = torch.optim.AdamW(
    #         [{"params": lora_params, "lr": lr, "weight_decay": 1e-4, "betas": (0.9, 0.999)}]
    #     )
    #     scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    #     criterion = self.global_criterion  # 使用 GoogLeNet 损失或普通交叉熵

    #     for ep in range(epochs):
    #         sl.train()
    #         total_loss, correct, total = 0.0, 0, 0
    #         for data, target in train_loader:
    #             data, target = data.to(self.device), target.to(self.device)
    #             optimizer.zero_grad(set_to_none=True)
    #             out = self.forward_with_lora(data, client_id)
    #             loss = criterion(out, target)
    #             loss.backward()
    #             torch.nn.utils.clip_grad_norm_(lora_params, 5.0)
    #             optimizer.step()

    #             total_loss += loss.item()
    #             pred = out.argmax(dim=1)
    #             correct += (pred == target).sum().item()
    #             total += target.size(0)

    #         scheduler.step()
    #         acc = correct / total
    #         print(f"[Single-LoRA] Epoch {ep+1}/{epochs} | loss={total_loss/len(train_loader):.4f} | train_acc={acc*100:.2f}%")

    #         test_acc = self.eval_single_lora_debug(client_id, test_loader)
    #         print(f"[Single-LoRA] Test accuracy: {test_acc:.2f}%\n")

    # def eval_single_lora_debug(self, client_id: int, test_loader):
    #     """单机 LoRA 测试函数"""
    #     base = self._model.module if isinstance(self._model, nn.DataParallel) else self._model
    #     base.eval()
    #     sl = self.client_shared_lora[client_id]
    #     sl.eval()
    #     correct, total = 0, 0
    #     with torch.no_grad():
    #         for data, target in test_loader:
    #             data, target = data.to(self.device), target.to(self.device)
    #             out = self.forward_with_lora(data, client_id)
    #             pred = out.argmax(dim=1)
    #             correct += (pred == target).sum().item()
    #             total += target.size(0)
    #     return 100.0 * correct / total
