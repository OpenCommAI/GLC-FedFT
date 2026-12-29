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

from typing import List
import torch 
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from ..utils.serialization import SerializationTool
from ..utils.functional import get_best_gpu


class ModelMaintainer(object):
    """Maintain PyTorch model.

    Provide necessary attributes and operation methods. More features with local or global model
    will be implemented here.

    Args:
        model (torch.nn.Module): PyTorch model.
        cuda (bool): Use GPUs or not.
        device (str, optional): Assign model/data to the given GPUs. E.g., 'device:0' or 'device:0,1'. Defaults to None. If device is None and cuda is True, FedLab will set the gpu with the largest memory as default.
    """
    def __init__(self,
                 model: torch.nn.Module,
                 cuda: bool,
                 device: str = None) -> None:
        self.cuda = cuda

        if cuda:
            # dynamic gpu acquire.
            if device is None:
                self.device = get_best_gpu()
            else:
                self.device = device
            self._model = deepcopy(model).cuda(self.device)
        else:
            self._model = deepcopy(model).cpu()

    def set_model(self, parameters: torch.Tensor):
        """Assign parameters to self._model."""
        SerializationTool.deserialize_model(self._model, parameters)

    @property
    def model(self) -> torch.nn.Module:
        """Return :class:`torch.nn.module`."""
        return self._model

    @property
    def model_parameters(self) -> torch.Tensor:
        """Return serialized model parameters."""
        return SerializationTool.serialize_model(self._model)

    @property
    def model_grads(self) -> torch.Tensor: 
        """Return serialized model gradients(base on model.state_dict(), Shape is the same as model_parameters)."""
        params = self._model.state_dict()
        for name, p in self._model.named_parameters():
            params[name].grad = p.grad
        for key in params:
            if params[key].grad is None:
                params[key].grad = torch.zeros_like(params[key])
        gradients = [param.grad.data.view(-1) for param in params.values()]
        m_gradients = torch.cat(gradients)
        m_gradients = m_gradients.cpu()
        return m_gradients

    @property
    def model_gradients(self) -> torch.Tensor:
        """Return serialized model gradients."""
        return SerializationTool.serialize_model_gradients(self._model)

    @property
    def shape_list(self) -> List[torch.Tensor]:
        """Return shape of model parameters.
        
        Currently, this attributes used in tensor compression.
        """
        shape_list = [param.shape for param in self._model.parameters()]
        return shape_list
class SerialModelMaintainer(ModelMaintainer):
    """"Maintain PyTorch model.

    Provide necessary attributes and operation methods. More features with local or global model
    will be implemented here.

    Args:
        model (torch.nn.Module): PyTorch model.
        num_clients (int): The number of independent models. 
        cuda (bool): Use GPUs or not.
        device (str, optional): Assign model/data to the given GPUs. E.g., 'device:0' or 'device:0,1'. Defaults to None. If device is None and cuda is True, FedLab will set the gpu with the largest idle memory as default.
        personal (bool, optional): If Ture is passed, SerialModelMaintainer will generate the copy of local parameters list and maintain them respectively. These paremeters are indexed by [0, num-1]. Defaults to False.
    """
    def __init__(self,
                 model: torch.nn.Module,
                 num_clients: int,
                 cuda: bool,
                 device: str = None,
                 personal: bool = False) -> None:
        super().__init__(model, cuda, device)
        if personal:
            self.parameters = [
                self.model_parameters for _ in range(num_clients)
            ]  # A list of Tensor
        else:
            self.parameters = None

    def set_model(self, parameters: torch.Tensor = None, id: int = None):
        """Assign parameters to self._model.

        Note:
            parameters and id can not be None at the same time. 
            If id is None, this function load the given parameters.
            If id is not None, this function load the parameters of given id first and the parameters attribute will be ignored.

        Args:
            parameters (torch.Tensor, optional): Model parameters. Defaults to None.
            id (int, optional): Load the model parameters of client id. Defaults to None.
        """
        if id is None:
            super().set_model(parameters)
        else:
            super().set_model(self.parameters[id])

class SerialHeteroModelMaintainer(ModelMaintainer):
    """Maintain multiple heterogeneous models with a pre-defined feature extractor.

    Args:
        model_config (dict): Configuration for client models (e.g., input_channels, hidden_channels).
        num_clients (int): Number of independent models.
        cuda (bool): Use GPUs or not.
        device (str, optional): Assign model/data to the given GPUs. Defaults to None.
        mu (float, optional): Loss weight for training. Defaults to 0.5.
        e_fc (int, optional): Number of epochs for feature extractor training. Defaults to 1.
    """
    def __init__(self, model_config, num_clients, cuda, device=None, mu=0.5, e_fc=1):
        if not isinstance(model_config, dict):
            raise ValueError("model_config must be a dictionary")
        required_keys = ['input_channels', 'hidden_channels', 'output_features', 'num_layers']
        for key in required_keys:
            if key not in model_config:
                raise ValueError(f"model_config missing required key: {key}")
        self.mu = mu
        self.e_fc = e_fc
        self.num_clients = num_clients
        self.client_models = [ClientModel(i, model_config) for i in range(num_clients)]
        self.global_feature_extractor = HomogeneousFeatureExtractor(
            input_channels=model_config['input_channels'],
            hidden_channels=model_config['hidden_channels'],
            output_features=model_config['output_features'],
            num_layers=model_config['num_layers']
        )
        if cuda:
            if device is None:
                self.device = get_best_gpu()
            else:
                self.device = device
            self.client_models = [model.cuda(self.device) for model in self.client_models]
            self.global_feature_extractor = self.global_feature_extractor.cuda(self.device)
        else:
            self.client_models = [model.cpu() for model in self.client_models]
            self.global_feature_extractor = self.global_feature_extractor.cpu()

    def set_model(self, parameters: torch.Tensor = None, id: int = None):
        """Assign the global feature extractor to all clients.

        Args:
            parameters (torch.Tensor, optional): Global feature extractor parameters. Defaults to None.
            id (int, optional): Not used in this context (for compatibility). Defaults to None.
        """
        if parameters is None:
            raise ValueError("Parameters cannot be None for global feature extractor update")
        if id is not None and (id < 0 or id >= self.num_clients):
            raise ValueError(f"Client id {id} out of range [0, {self.num_clients-1}]")
        SerializationTool.deserialize_model(self.global_feature_extractor, parameters)
        for model in self.client_models:
            model.set_feature_extractor_params(parameters)

    @property
    def model_parameters(self) -> torch.Tensor:
        """Return serialized parameters of the global feature extractor (for compatibility)."""
        return self.global_feature_extractor.get_params()

    @property
    def shape_list(self) -> List[torch.Tensor]:
        """Return shape of global feature extractor parameters."""
        return [param.shape for param in self.global_feature_extractor.parameters()]

    def update_global_feature_extractor(self, params):
        """Update global feature extractor with new parameters from server."""
        SerializationTool.deserialize_model(self.global_feature_extractor, params)
        for model in self.client_models:
            model.set_feature_extractor_params(params)

    def get_feature_extractor_params(self, id):
        """Return parameters of feature extractor for a specific client (read-only)."""
        return self.client_models[id].get_feature_extractor_params()

class HomogeneousFeatureExtractor(nn.Module):
    def __init__(self, input_channels=3, hidden_channels=64, output_features=128, num_layers=2):
        super().__init__()
        layers = [
            nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ]
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ])
        self.feature_extractor = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(hidden_channels, output_features)

    def forward(self, x):
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def get_params(self):
        return SerializationTool.serialize_model(self)

    def set_params(self, params):
        SerializationTool.deserialize_model(self, params)
        
import torch
import torch.nn as nn

class ClientModel(nn.Module):
    """
    动态异构客户端模型：每个客户端可配置不同的网络结构，客户端数量可在配置中随时调整。

    Args:
        client_id (int): 客户端索引，范围 [0, num_clients)
        config (dict): 全局配置，必须包含以下字段：
            - input_channels (int)
            - hidden_channels (int)
            - output_features (int)
            - num_layers (int)
            - num_clients (int)
            - hetero_model_configs (list of dict): 每个子字典定义一个客户端的模型结构，字段示例：
                * hidden_dims (List[int])
                * use_dropout (bool)
                * dropout_rate (float)
    """
    def __init__(self, client_id: int, config: dict):
        super().__init__()
        num_clients = config.get('num_clients', len(config.get('hetero_model_configs', [])))
        if not (0 <= client_id < num_clients):
            raise ValueError(f"client_id must be in [0, {num_clients}), got {client_id}")
        self.client_id = client_id

        # 公共特征提取器
        self.feature_extractor = HomogeneousFeatureExtractor(
            input_channels=config['input_channels'],
            hidden_channels=config['hidden_channels'],
            output_features=config['output_features'],
            num_layers=config['num_layers']
        )

        # 异构子模型参数
        hetero_cfg_list = config['hetero_model_configs']
        if len(hetero_cfg_list) != num_clients:
            raise ValueError("hetero_model_configs 长度必须等于 num_clients")
        hetero_cfg = hetero_cfg_list[client_id]
        self.heterogeneous_model = self._build_heterogeneous_model(
            input_dim=config['output_features'],
            cfg=hetero_cfg
        )

    def _build_heterogeneous_model(self, input_dim: int, cfg: dict) -> nn.Sequential:
        """
        根据单个客户端的 cfg 构建 Sequential 异构模型
        cfg 字段：
            - hidden_dims: 隐藏层维度列表
            - use_dropout: 是否使用 Dropout
            - dropout_rate: Dropout 概率
        """
        layers = []
        curr_dim = input_dim
        for hidden_dim in cfg.get('hidden_dims', []):
            layers.append(nn.Linear(curr_dim, hidden_dim))
            layers.append(nn.ReLU())
            if cfg.get('use_dropout', False):
                rate = cfg.get('dropout_rate', 0.5)
                layers.append(nn.Dropout(rate))
            curr_dim = hidden_dim
        # 最后输出层固定为 10 类
        layers.append(nn.Linear(curr_dim, cfg.get('output_dim', 10)))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        return self.heterogeneous_model(features)

    def get_feature_extractor_params(self):
        return self.feature_extractor.get_params()

    def set_feature_extractor_params(self, params):
        self.feature_extractor.set_params(params)

    def get_heterogeneous_params(self):
        return SerializationTool.serialize_model(self.heterogeneous_model)
