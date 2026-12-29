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

import torch
from torch import nn
import random
from copy import deepcopy

from typing import List
from ...utils import Logger, Aggregators, SerializationTool
from ...utils.functional import evaluate
from ...core.server.handler import ServerHandler
from ..client_sampler.base_sampler import FedSampler
from ..client_sampler.uniform_sampler import RandomSampler


class SyncServerHandler(ServerHandler):
    """Synchronous Parameter Server Handler.

    Backend of synchronous parameter server: this class is responsible for backend computing in synchronous server.

    Synchronous parameter server will wait for every client to finish local training process before
    the next FL round.

    Details in paper: http://proceedings.mlr.press/v54/mcmahan17a.html

    Args:
        model (torch.nn.Module): model trained by federated learning.
        global_round (int): stop condition. Shut down FL system when global round is reached.
        num_clients (int): number of clients in FL. Default: 0 (initialized external).
        sample_ratio (float): the result of ``sample_ratio * num_clients`` is the number of clients for every FL round.
        cuda (bool): use GPUs or not. Default: ``False``.
        device (str, optional): assign model/data to the given GPUs. E.g., 'device:0' or 'device:0,1'. Defaults to None. If device is None and cuda is True, FedLab will set the gpu with the largest memory as default.
        sampler (FedSampler, optional): assign a sampler to define the client sampling strategy. Default: random sampling with :class:`FedSampler`.
        logger (Logger, optional): object of :class:`Logger`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        global_round: int,
        num_clients: int = 0,
        sample_ratio: float = 1,
        cuda: bool = False,
        device: str = None,
        sampler: FedSampler = None,
        logger: Logger = None,
    ):
        super(SyncServerHandler, self).__init__(model, cuda, device)

        self._LOGGER = Logger() if logger is None else logger
        assert 0.0 <= sample_ratio <= 1.0

        # basic setting
        self.num_clients = num_clients
        self.sample_ratio = sample_ratio
        self.sampler = sampler

        # client buffer
        self.round_clients = max(
            1, int(self.sample_ratio * self.num_clients)
        )  # for dynamic client sampling
        self.client_buffer_cache = []

        # stop condition
        self.global_round = global_round
        self.round = 0

    @property
    def downlink_package(self) -> List[torch.Tensor]:
        """Property for manager layer. Server manager will call this property when activates clients."""
        return [self.model_parameters]

    @property
    def num_clients_per_round(self):
        return self.round_clients

    @property
    def if_stop(self):
        """:class:`NetworkManager` keeps monitoring this attribute, and it will stop all related processes and threads when ``True`` returned."""
        return self.round >= self.global_round

    # for built-in sampler
    # @property
    # def num_clients_per_round(self):
    #     return max(1, int(self.sample_ratio * self.num_clients))

    # def setup_optim(self, num_clients):
    #     self.num_clients = num_clients

    def sample_clients(self, num_to_sample=None):
        """Return a list of client rank indices selected randomly. The client ID is from ``0`` to
        ``self.num_clients -1``."""
        # selection = random.sample(range(self.num_clients),
        #                           self.num_clients_per_round)
        # If the number of clients per round is not fixed, please change the value of self.sample_ratio correspondly.
        # self.sample_ratio = float(len(selection))/self.num_clients
        # assert self.num_clients_per_round == len(selection)

        if self.sampler is None:
            self.sampler = RandomSampler(self.num_clients)
        # new version with built-in sampler
        num_to_sample = self.round_clients if num_to_sample is None else num_to_sample
        sampled = self.sampler.sample(self.round_clients)
        self.round_clients = len(sampled)

        assert self.num_clients_per_round == len(sampled)
        return sorted(sampled)

    def global_update(self, buffer):
        parameters_list = [ele[0] for ele in buffer]
        serialized_parameters = Aggregators.fedavg_aggregate(parameters_list)
        SerializationTool.deserialize_model(self._model, serialized_parameters)

    def load(self, payload: List[torch.Tensor]) -> bool:
        """Update global model with collected parameters from clients.

        Note:
            Server handler will call this method when its ``client_buffer_cache`` is full. User can
            overwrite the strategy of aggregation to apply on :attr:`model_parameters_list`, and
            use :meth:`SerializationTool.deserialize_model` to load serialized parameters after
            aggregation into :attr:`self._model`.

        Args:
            payload (list[torch.Tensor]): A list of tensors passed by manager layer.
        """
        assert len(payload) > 0
        self.client_buffer_cache.append(deepcopy(payload))

        assert len(self.client_buffer_cache) <= self.num_clients_per_round

        if len(self.client_buffer_cache) == self.num_clients_per_round:
            self.global_update(self.client_buffer_cache)
            self.round += 1

            # reset cache
            self.client_buffer_cache = []

            return True  # return True to end this round.
        else:
            return False

    def setup_dataset(self, dataset) -> None:
        self.dataset = dataset

    def evaluate(self):
        self._model.eval()
        test_loader = self.dataset.get_dataloader(type="test", batch_size=128)
        loss_, acc_ = evaluate(self._model, nn.CrossEntropyLoss(), test_loader)
        self._LOGGER.info(
            f"Round [{self.round - 1}/{self.global_round}] test performance on server: \t Loss: {loss_:.5f} \t Acc: {100*acc_:.3f}%"
        )

        return loss_, acc_


class AsyncServerHandler(ServerHandler):
    """Asynchronous Parameter Server Handler

    Update global model immediately after receiving a ParameterUpdate message
    Paper: https://arxiv.org/abs/1903.03934

    Args:
        model (torch.nn.Module): Global model in server
        global_round (int): stop condition. Shut down FL system when global round is reached.
        num_clients (int): number of clients in FL.
        cuda (bool): Use GPUs or not.
        device (str, optional): Assign model/data to the given GPUs. E.g., 'device:0' or 'device:0,1'. Defaults to None. If device is None and cuda is True, FedLab will set the gpu with the largest memory as default.
        logger (Logger, optional): Object of :class:`Logger`.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        global_round: int,
        num_clients: int,
        cuda: bool = False,
        device: str = None,
        logger: Logger = None,
        
    ):
        super(AsyncServerHandler, self).__init__(model, cuda, device)
        self._LOGGER = Logger() if logger is None else logger
        self.num_clients = num_clients
        self.round = 0
        self.global_round = global_round
        self.prev_lora_agg = None


    @property
    def if_stop(self):
        """:class:`NetworkManager` keeps monitoring this attribute, and it will stop all related processes and threads when ``True`` returned."""
        return self.round >= self.global_round

    @property
    def downlink_package(self):
        return [self.model_parameters, torch.Tensor([self.round])]

    def setup_optim(self, alpha, strategy="constant", a=10, b=4):
        """Setup optimization configuration.

        Args:
            alpha (float): Weight used in async aggregation.
            strategy (str, optional): Adaptive strategy. ``constant``, ``hinge`` and ``polynomial`` is optional. Default: ``constant``.. Defaults to 'constant'.
            a (int, optional): Parameter used in async aggregation.. Defaults to 10.
            b (int, optional): Parameter used in async aggregation.. Defaults to 4.
        """
        # async aggregation params
        self.alpha = alpha
        self.strategy = strategy  
        self.a = a
        self.b = b

    def global_update(self, buffer):
        client_model_parameters, model_time = buffer[0], buffer[1].item()
        """ "update global model from client_model_queue"""
        alpha_T = self.adapt_alpha(model_time)
        aggregated_params = Aggregators.fedasync_aggregate(
            self.model_parameters, client_model_parameters, alpha_T
        )  # use aggregator
        SerializationTool.deserialize_model(self._model, aggregated_params)

    def load(self, payload: List[torch.Tensor]) -> bool:
        self.global_update(payload)
        self.round += 1

    def adapt_alpha(self, receive_model_time):
        """update the alpha according to staleness"""
        staleness = self.round - receive_model_time
        if self.strategy == "constant":
            return torch.mul(self.alpha, 1)
        elif self.strategy == "hinge" and self.b is not None and self.a is not None:
            if staleness <= self.b:
                return torch.mul(self.alpha, 1)
            else:
                return torch.mul(self.alpha, 1 / (self.a * ((staleness - self.b) + 1)))
        elif self.strategy == "polynomial" and self.a is not None:
            return torch.mul(self.alpha, (staleness + 1) ** (-self.a))
        else:
            raise ValueError("Invalid strategy {}".format(self.strategy))
        
def _aggregate_lora_ab(dict_list, prev_agg = None, weights=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    pkgs, wts = [], []
    if weights is None:
        for item in dict_list:
            if not isinstance(item, dict):
                pkgs.append({})
                wts.append(1.0)
                continue
            if any(k in item for k in ('A', 'B', 'AB')):
                pkgs.append({'__single__': item})
                wts.append(float(item.get('num_samples', 1.0)))
            else:
                layer_map = {k: v for k, v in item.items() if k != 'num_samples'}
                pkgs.append(layer_map)
                wts.append(float(item.get('num_samples', 1.0)))
    else:
        for item in dict_list:
            if any(k in item for k in ('A', 'B', 'AB')):
                pkgs.append({'__single__': item})
            else:
                pkgs.append({k: v for k, v in item.items() if k != 'num_samples'})
        wts = [float(w) for w in weights]

    layer_keys = set()
    for d in pkgs:
        layer_keys.update(d.keys())

    def compose_AB_weight_semantics(entry: dict) -> torch.Tensor:
        if "AB" in entry and entry["AB"] is not None:
            return entry["AB"].to(device=device, dtype=dtype, non_blocking=True)

        A, B = entry["A"], entry["B"]
        A = A.to(device=device, dtype=dtype, non_blocking=True)
        B = B.to(device=device, dtype=dtype, non_blocking=True)

        if A.ndim == 2 and B.ndim == 2:  # Linear
            return (A @ B).t().contiguous()
        if A.ndim == 4 and B.ndim == 4:  # Conv
            return (B.unsqueeze(2) * A.unsqueeze(0)).sum(dim=1).contiguous()

        AB = torch.tensordot(B, A, dims=([1], [0]))
        if AB.ndim >= 4:
            in_dim = AB.ndim - 3
            order = [0, in_dim] + [i for i in range(1, AB.ndim) if i != in_dim]
            AB = AB.permute(order).squeeze(-1).squeeze(-1)
        return AB.contiguous()

    agg = {}
    grad_norm_sq = 0.0 

    for k in layer_keys:
        acc, den = None, 0.0
        for d, w in zip(pkgs, wts):
            if k not in d:
                continue
            entry = d[k]
            AB = compose_AB_weight_semantics(entry)
            if acc is None:
                acc = AB.mul(w)
            else:
                acc.add_(AB, alpha=w)
            den += w

        if acc is not None and den > 0:
            acc.div_(den)
            key = k if k != '__single__' else 'lora.single'
            agg[key] = {"AB": acc.contiguous()}

            if prev_agg is not None and key in prev_agg:
                delta = acc - prev_agg[key]["AB"].to(acc.device)
            else:
                delta = acc

            grad_norm_sq += (delta ** 2).sum().item()
            # # 累加 ΔW 聚合能量
            # grad_norm_sq += (acc ** 2).sum().item()

    grad_norm = grad_norm_sq ** 0.5
    # print(f"[LoRA FedAvg] ∥ΔW_agg∥ = {grad_norm:.6f}")

    return agg, grad_norm, grad_norm_sq


# def _aggregate_lora_ab(dict_list, weights=None):
#     """在 GPU 上执行 LoRA AB 聚合"""
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     dtype = torch.float32

#     pkgs, wts = [], []
#     if weights is None:
#         for item in dict_list:
#             if not isinstance(item, dict):
#                 pkgs.append({})
#                 wts.append(1.0)
#                 continue
#             if any(k in item for k in ('A', 'B', 'AB')):
#                 pkgs.append({'__single__': item})
#                 wts.append(float(item.get('num_samples', 1.0)))
#             else:
#                 layer_map = {k: v for k, v in item.items() if k != 'num_samples'}
#                 pkgs.append(layer_map)
#                 wts.append(float(item.get('num_samples', 1.0)))
#     else:
#         for item in dict_list:
#             if any(k in item for k in ('A', 'B', 'AB')):
#                 pkgs.append({'__single__': item})
#             else:
#                 pkgs.append({k: v for k, v in item.items() if k != 'num_samples'})
#         wts = [float(w) for w in weights]

#     layer_keys = set()
#     for d in pkgs:
#         layer_keys.update(d.keys())
    

#     def compose_AB_weight_semantics(entry: dict) -> torch.Tensor:
#         # 直接给出 AB
#         if "AB" in entry and entry["AB"] is not None:
#             return entry["AB"].to(device=device, dtype=dtype, non_blocking=True)

#         A, B = entry["A"], entry["B"]
#         A = A.to(device=device, dtype=dtype, non_blocking=True)
#         B = B.to(device=device, dtype=dtype, non_blocking=True)

#         if A.ndim == 2 and B.ndim == 2:          # Linear: A[in,r], B[r,out]
#             return (A @ B).t().contiguous()      # 输出 [out,in]

#         if A.ndim == 4 and B.ndim == 4:          # Conv: A[r,in,1,1], B[out,r,kh,kw]
#             return torch.einsum('orxy,ri11->oixy', B, A).contiguous()

#         # 兜底逻辑：与原版一致
#         AB = torch.tensordot(B, A, dims=([1], [0]))
#         if AB.ndim >= 4:
#             in_dim = AB.ndim - 3
#             order = [0, in_dim] + [i for i in range(1, AB.ndim) if i != in_dim]
#             AB = AB.permute(order).squeeze(-1).squeeze(-1)
#         return AB.contiguous()

#     agg = {}
#     for k in layer_keys:
#         acc, den = None, 0.0
#         for d, w in zip(pkgs, wts):
#             if k not in d:
#                 continue
#             entry = d[k]
#             AB = compose_AB_weight_semantics(entry)
#             if acc is None:
#                 acc = AB.mul(w)
#             else:
#                 acc.add_(AB, alpha=w)
#             den += w
#         if acc is not None and den > 0:
#             acc.div_(den)
#             key = k if k != '__single__' else 'lora.single'
#             agg[key] = {"AB": acc.contiguous()}

#     return agg

# def _aggregate_lora_ab(dict_list, weights=None):
#     pkgs, wts = [], []
#     if weights is None:
#         for item in dict_list:
#             if not isinstance(item, dict):
#                 pkgs.append({})
#                 wts.append(1.0)
#                 continue
#             if any(k in item for k in ('A', 'B', 'AB')):
#                 pkgs.append({'__single__': item})
#                 wts.append(float(item.get('num_samples', 1.0)))
#             else:
#                 layer_map = {k: v for k, v in item.items() if k not in ('num_samples',)}
#                 pkgs.append(layer_map)
#                 wts.append(float(item.get('num_samples', 1.0)))
#     else:
#         for item in dict_list:
#             if any(k in item for k in ('A', 'B', 'AB')):
#                 pkgs.append({'__single__': item})
#             else:
#                 pkgs.append({k: v for k, v in item.items() if k not in ('num_samples',)})
#         wts = [float(w) for w in weights]


#     layer_keys = set()
#     for d in pkgs:
#         layer_keys.update(d.keys())

#     def compose_AB_weight_semantics(entry: dict) -> torch.Tensor:
#         if "AB" in entry and entry["AB"] is not None:
#             return entry["AB"].to(dtype=torch.float32)

#         A, B = entry["A"], entry["B"]
#         if A.ndim == 2 and B.ndim == 2:
#             return (A @ B).t().to(dtype=torch.float32)  # Linear -> [out,in]

#         AB = torch.tensordot(B, A, dims=([1], [0])).to(dtype=torch.float32)
#         if AB.ndim >= 4:
#             in_dim = AB.ndim - 3
#             order = [0, in_dim] + [i for i in range(1, AB.ndim) if i != in_dim]
#             AB = AB.permute(order).squeeze(-1).squeeze(-1)
#         return AB.contiguous()

#     agg = {}
#     for k in layer_keys:
#         acc, den = None, 0.0  
#         for d, w in zip(pkgs, wts):
#             if k not in d:
#                 continue
#             entry = d[k]
#             AB = compose_AB_weight_semantics(entry)
#             acc = AB.mul(w) if acc is None else acc.add_(AB, alpha=w)
#             den += w
#         if acc is not None and den > 0:
#             acc.div_(den)  
#             key = k if k != '__single__' else 'lora.single'
#             agg[key] = {"AB": acc.contiguous()}

#     return agg

class SyncServerHandler_LoRA(ServerHandler):
    def __init__(self, model, global_round, num_clients=0, sample_ratio=1,
                 cuda=False, device=None, sampler: FedSampler=None, logger: Logger=None):
        super(SyncServerHandler_LoRA, self).__init__(model, cuda, device)
        self._LOGGER = Logger() if logger is None else logger
        assert 0.0 <= sample_ratio <= 1.0

        self.num_clients = num_clients
        self.sample_ratio = sample_ratio
        self.sampler = sampler

        self.round_clients = max(1, int(self.sample_ratio * self.num_clients))
        self.client_buffer_cache = []

        self.global_round = global_round
        self.round = 0
        self.prev_lora_agg = None

        self.lora_only = True       
        self._agg_lora = {}       

    # @property
    # def downlink_package(self) -> List[torch.Tensor]:
    #     if self.lora_only:
    #         return [deepcopy(self._agg_lora) if self._agg_lora is not None else {}]
       
    #     return [self.model_parameters]

    @property
    
    def downlink_package(self) -> List[torch.Tensor]:
        if self.lora_only is True:
            # LoRA 模式，允许空下发
            return [deepcopy(self._agg_lora) if self._agg_lora is not None else {}]
        else:
            # 默认下发整模型参数
            return [self.model_parameters]


    def sample_clients(self, n_round, num_to_sample=None):
        if self.sampler is None:
            self.sampler = RandomSampler(self.num_clients)
        num_to_sample = self.round_clients if num_to_sample is None else num_to_sample
        # random.seed(n_round + 42)  # 42作为基础种子
        sampled = self.sampler.sample(self.round_clients)
        self.round_clients = len(sampled)
        assert self.num_clients_per_round == len(sampled)
        return sorted(sampled)

    # def global_update(self, buffer, beta: float = 0.3):
    #     if self.lora_only:
    #         # 当前轮客户端平均
    #         agg_current = _aggregate_lora_ab(buffer, weights=None)

    #         # 如果存在上一轮 server 参数，做动量聚合
    #         if hasattr(self, "_agg_lora") and self._agg_lora:
    #             agg_new = {}
    #             for k in agg_current.keys():
    #                 AB_old = self._agg_lora[k]["AB"]
    #                 AB_avg = agg_current[k]["AB"]
    #                 # 动量聚合
    #                 agg_new[k] = {"AB": beta * AB_old + (1 - beta) * AB_avg}
    #             self._agg_lora = agg_new
    #         else:
    #             # 第一轮，直接使用平均
    #             self._agg_lora = agg_current

    #         self._LOGGER.info("[Server] Aggregated LoRA (AB) updated with momentum.")
    #         return

    def global_update(self, buffer):
        if self.lora_only:
            self._agg_lora, self.grad_norm, self.grad_norm_sq = _aggregate_lora_ab(buffer, prev_agg = self.prev_lora_agg, weights=None)
            self.prev_lora_agg = self._agg_lora
            self._LOGGER.info("[Server] Aggregated LoRA (AB) updated.")
            return self.grad_norm_sq

        # parameters_list = [ele[0] for ele in buffer]
        # serialized_parameters = Aggregators.fedavg_aggregate(parameters_list)
        # SerializationTool.deserialize_model(self._model, serialized_parameters)

    def load(self, payload,nums):
        assert payload is not None and len(payload) > 0
        self.client_buffer_cache.append(deepcopy(payload))
        # assert len(self.client_buffer_cache) <= self.num_clients_per_round
        if len(self.client_buffer_cache) == nums:
            grad_norm_sq = self.global_update(self.client_buffer_cache)
            self.round += 1
            self.client_buffer_cache = []
            return True, grad_norm_sq
        else:
            return False, None

    @property
    def num_clients_per_round(self):
        return self.round_clients

    @property
    def if_stop(self):
        return self.round >= self.global_round

    def setup_dataset(self, dataset) -> None:
        self.dataset = dataset

    def evaluate(self):
        self._model.eval()
        test_loader = self.dataset.get_dataloader(type="test", batch_size=128)
        loss_, acc_ = evaluate(self._model, nn.CrossEntropyLoss(), test_loader)
        self._LOGGER.info(
            f"Round [{self.round - 1}/{self.global_round}] test performance on server: \t Loss: {loss_:.5f} \t Acc: {100*acc_:.3f}%"
        )
        return loss_, acc_
