import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np


DU_COMPUTE_TEMPERATURE = 2.0

class UserUpdateNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()

        # 改进的网络结构，添加LayerNorm和更好的初始化
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)

        self.z_head = nn.Linear(hidden_dim, 1)
        self.bw_weight_head = nn.Linear(hidden_dim, 1)
        self.compute_ratio_head = nn.Linear(hidden_dim, 1)

        # 权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 使用残差连接和LayerNorm
        device = next(self.parameters()).device
        x.to(device)
        out = F.relu(self.ln1(self.fc1(x)))
        residual = out
        out = F.relu(self.ln2(self.fc2(out)))
        out = F.relu(self.ln3(self.fc3(out))) + residual  # 残差连接

        z_logit = self.z_head(out)
        z_prob = torch.sigmoid(z_logit)
        
        # 改进的STE
        z_hard = (z_prob > 0.5).float()
        z_out = z_hard - z_prob.detach() + z_prob

        bw_weight = torch.sigmoid(self.bw_weight_head(out)) + 0.1

        comp_ratio = torch.sigmoid(self.compute_ratio_head(out) / DU_COMPUTE_TEMPERATURE)

        return z_out, bw_weight, comp_ratio


class DeepUnfoldedPDD(nn.Module):
    def __init__(self, sce, paras, fmax, global_loss_norm, local_loss_norm, num_layers, B_max, hidden_dim=32):
        super().__init__()
        self.num_users = sce.clients
        self.num_layers = num_layers
        self.total_bandwidth = B_max
        self.sce = sce
        self.paras = paras
        self.fmax = fmax
        self.global_loss_norm = global_loss_norm
        self.local_loss_norm = local_loss_norm


        self.user_nets = nn.ModuleList([
            UserUpdateNet(input_dim=7, hidden_dim=hidden_dim)
            for _ in range(self.num_users)
        ])

        # 改为可学习的rou参数，并更好的初始化
        self.rou = nn.Parameter(torch.ones(num_layers, 2) * 1.5)
        
        # 梯度裁剪值
        self.grad_clip_value = 0.5

                # 每用户的计算上限 f_max（支持标量或 per-user tensor/list）
        if isinstance(self.fmax, (float, int)):
            self.register_buffer("per_user_fmax", torch.tensor(float(self.fmax)))
        else:
            pf = torch.as_tensor(self.fmax, dtype=torch.float32)
            assert pf.numel() == self.num_users, \
                f"per_user_fmax 的长度必须等于用户数 {self.num_users}，当前是 {pf.numel()}"
            if pf.ndim == 1:
                pf = pf.unsqueeze(0)  # [1, U]
            elif pf.ndim == 2:
                assert pf.shape[0] in (1,), "per_user_fmax 应为 [U] 或 [1, U]"
            else:
                raise ValueError("per_user_fmax 维度错误，应为标量、[U] 或 [1,U]")
            self.register_buffer("per_user_fmax", pf)  # [1, U]


    def clip_gradients(self):
        """梯度裁剪方法"""
        torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip_value)

    def _expand_fmax(self, batch_size, device):
        """
        将 per_user_fmax 展成 [B, U] 以便逐样本逐用户使用
        """
        if self.per_user_fmax.ndim == 0:
            # 标量：每用户相同
            return self.per_user_fmax.view(1, 1).repeat(batch_size, self.num_users).to(device)
        else:
            # [1, U]：按 batch 扩展
            return self.per_user_fmax.to(device).repeat(batch_size, 1)
        
    def forward(self, system_state):
        device = next(self.parameters()).device
        system_state = system_state.to(device)

        batch_size = system_state.shape[0]
        device = system_state.device
        
        # 更好的初始化，避免零初始化
        z = torch.zeros(batch_size, self.num_users, device=device)
        B = torch.zeros(batch_size, self.num_users, device=device)
        lambda_1 = torch.ones(batch_size, 1, device=device) * 0.1
        lambda_2 = torch.ones(batch_size, 1, device=device) * 0.1
        fmax_per_user = self._expand_fmax(batch_size, device)

        all_decisions = []

        for layer_idx in range(self.num_layers):
            new_z, bw_weights, comp_ratios = [], [], []

            # 计算全局信息（添加数值稳定性）
            current_total_bw = torch.sum(B, dim=1, keepdim=True)
            remaining_bw = self.total_bandwidth - current_total_bw
            bw_utilization = current_total_bw / (self.total_bandwidth + 1e-8)
            total_selected_users = torch.sum(z, dim=1, keepdim=True)

            # 第一阶段：收集所有用户的决策和权重
            for user_idx in range(self.num_users):
                other_bw = current_total_bw - B[:, user_idx:user_idx + 1]
                other_z = total_selected_users - z[:, user_idx:user_idx + 1]

                input_features = torch.cat([
                    other_bw,
                    other_z,
                    bw_utilization,
                    remaining_bw / (self.total_bandwidth + 1e-8),
                    lambda_1,
                    lambda_2,
                    system_state[:, user_idx:user_idx + 1]
                ], dim=-1)

                z_user, bw_weight, comp_r = self.user_nets[user_idx](input_features)
                new_z.append(z_user)
                bw_weights.append(bw_weight)
                comp_ratios.append(comp_r) 

            z = torch.cat(new_z, dim=1)
            bw_weights = torch.cat(bw_weights, dim=1)
            comp_ratios = torch.cat(comp_ratios, dim=1)
            # 第二阶段：统一分配总带宽
            selected_mask = z
            active_weights = bw_weights * selected_mask
            
            # 归一化权重（确保数值稳定性）
            sum_weights = torch.sum(active_weights, dim=1, keepdim=True)
            sum_weights = torch.clamp(sum_weights, min=1e-8)
            normalized_weights = active_weights / sum_weights
            
            # 分配总带宽
            B = normalized_weights * self.total_bandwidth * selected_mask

            # 阈值处理
            # B_threshold = 1e2
            # small_mask = (B < B_threshold)
            # B = torch.where(small_mask, torch.zeros_like(B), B)
            # z = torch.where(small_mask, torch.zeros_like(z), z)

            # 计算资源分配
            p_floor, g_floor = 0.15, 0.15
            fmax = torch.clamp(fmax_per_user, min=0.0)
            sel  = selected_mask
            nsel = 1.0 - sel
            r    = comp_ratios
            fp_base = p_floor * fmax * sel
            fg_base = g_floor * fmax * sel
            remain = (fmax - fp_base - fg_base).clamp_min(0.0)
            fp_sel = fp_base + remain * r * sel
            fg_sel = fg_base + remain * (1.0 - r) * sel
            fp_nsel = fmax * nsel
            fg_nsel = torch.zeros_like(fmax)
            f_p = fp_sel + fp_nsel
            f_g = fg_sel + fg_nsel
        
            # 计算约束违反
            actual_total_bw = torch.sum(B, dim=1, keepdim=True)
            bw_error = torch.abs(actual_total_bw - self.total_bandwidth)

            total_users = torch.sum(z, dim=1, keepdim=True)

            # 收敛性约束违反（添加数值稳定性）
            term1 = (self.paras.S ** 2 / self.num_users) * self.paras.H * (
                        self.paras.r_max - (self.paras.r_a + self.paras.r_b) / 2.0) * (self.paras.W ** 2)
            term2 = (self.paras.S ** 2) * (self.paras.global_lr ** 2) * self.paras.N * (self.paras.N - 1.0) * (
                        2.0 * self.paras.N - 1.0) / 6.0 * (self.paras.G ** 2)
            term3 = self.paras.S * self.paras.global_lr * (self.paras.N ** 2) * (self.paras.G ** 2)
            term4 = 4 * (self.paras.S ** 2) * (self.paras.global_lr ** 2) * (self.paras.N ** 2) * (
                        self.paras.G ** 2) / (self.num_users - 1)
            alpha = term1 + term2 + term3 - term4
            beta = 4 * (self.paras.S ** 2) * (self.paras.global_lr ** 2) * (self.paras.N ** 2) * (self.paras.G ** 2) / (
                        max(self.num_users - 1, 1))
            self.global_loss_norm = float(self.global_loss_norm[0]) if isinstance(self.global_loss_norm, (list, tuple)) else float(self.global_loss_norm)
            global_violation = torch.relu(-(self.paras.global_lr ** 2) * self.global_loss_norm + (alpha + beta / torch.clamp(total_users, min=1.0) - self.sce.eta_max))
            
            # energy_violation = torch.relu(alpha + beta / (total_users + 1e-8) - self.sce.eta_max)

            # # 计算计算资源约束违反
            # comp_violation = torch.relu(z * self.sce.f_g + self.sce.f_p - self.sce.f_max)

            # 更新对偶变量
            lambda_1 = torch.relu(lambda_1 + self.rou[layer_idx, 0] * bw_error)
            lambda_2 = torch.relu(lambda_2 + self.rou[layer_idx, 1] * global_violation)

            all_decisions.append((z, B, f_p, f_g, lambda_1, lambda_2, self.rou[layer_idx, 0], self.rou[layer_idx, 1]))

        return all_decisions


