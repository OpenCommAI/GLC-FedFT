# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# # ------------------ MetaController ------------------
# class MetaController(nn.Module):
#     def __init__(self, state_dim=20, hidden=64, num_layers=50):
#         super().__init__()
#         self.num_layers = num_layers
#         self.net = nn.Sequential(
#             nn.Linear(state_dim, hidden),
#             nn.ReLU(),
#             nn.Linear(hidden, hidden),
#             nn.ReLU(),
#             nn.Linear(hidden, num_layers * 1)
#         )

#     def forward(self, state: torch.Tensor):
#         rho_raw = self.net(state)
#         rho = F.softplus(rho_raw) + 1e-6
#         rho = rho.view(-1, self.num_layers, 1)
#         rho = torch.clamp(rho, max=3.0)
#         return rho


# # ------------------ UserUpdateNet ------------------
# class UserUpdateNet(nn.Module):
#     def __init__(self, input_dim=7, hidden_dim=64):
#         super().__init__()
#         self.fc1 = nn.Linear(input_dim, hidden_dim)
#         self.ln1 = nn.LayerNorm(hidden_dim)
#         self.fc2 = nn.Linear(hidden_dim, hidden_dim)
#         self.ln2 = nn.LayerNorm(hidden_dim)
#         self.fc3 = nn.Linear(hidden_dim, hidden_dim)
#         self.ln3 = nn.LayerNorm(hidden_dim)

#         self.z_head = nn.Linear(hidden_dim, 1)
#         self.bw_weight_head = nn.Linear(hidden_dim, 1)
#         self.compute_ratio_head = nn.Linear(hidden_dim, 1)
#         self._initialize_weights()

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0)

#     def forward(self, x):
#         out = F.relu(self.ln1(self.fc1(x)))
#         residual = out
#         out = F.relu(self.ln2(self.fc2(out)))
#         out = F.relu(self.ln3(self.fc3(out))) + residual
#         z_prob = torch.sigmoid(self.z_head(out))
#         z_hard = (z_prob > 0.5).float()
#         z_out = z_hard - z_prob.detach() + z_prob
#         bw_weight = torch.sigmoid(self.bw_weight_head(out)) + 0.1
#         comp_ratio = torch.sigmoid(self.compute_ratio_head(out))
#         return z_out, bw_weight, comp_ratio


# # ------------------ DeepUnfoldedPDDMeta ------------------
# class DeepUnfoldedPDDMeta(nn.Module):
#     def __init__(self, sce, paras, fmax, num_layers, B_max, hidden_dim=32):
#         super().__init__()
#         self.num_users = sce.clients
#         self.num_layers = num_layers
#         self.total_bandwidth = B_max
#         self.sce = sce
#         self.paras = paras
#         self.fmax = fmax
#         # self.global_loss_norm = global_loss_norm
#         # self.local_loss_norm = local_loss_norm

#         self.user_nets = nn.ModuleList([
#             UserUpdateNet(input_dim=1, hidden_dim=hidden_dim)
#             for _ in range(self.num_users)
#         ])
#         self.meta = MetaController(state_dim=20, hidden=64, num_layers=num_layers)
#         self.grad_clip_value = 0.5

#         if isinstance(self.fmax, (float, int)):
#             self.register_buffer("per_user_fmax", torch.tensor(float(self.fmax)))
#         else:
#             pf = torch.as_tensor(self.fmax, dtype=torch.float32)
#             assert pf.numel() == self.num_users
#             self.register_buffer("per_user_fmax", pf)

#     def clip_gradients(self):
#         torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip_value)

#     def _expand_fmax(self, batch_size, device):
#         if self.per_user_fmax.ndim == 0:
#             return self.per_user_fmax.view(1, 1).expand(batch_size, self.num_users).to(device)
#         return self.per_user_fmax.unsqueeze(0).expand(batch_size, -1).to(device)

#     def _compute_constraint_violations(self, z, B, total_users):
#         bw_error = torch.sum(B, dim=1, keepdim=True) - self.total_bandwidth
#         # term1 = (self.paras.S ** 2 / self.num_users) * self.paras.H * (
#         #     self.paras.r_max - (self.paras.r_a + self.paras.r_b) / 2.0
#         # ) * (self.paras.W ** 2)
#         # term2 = (self.paras.S ** 2) * (self.paras.global_lr ** 2) * self.paras.N * (self.paras.N - 1.0) * (
#         #     2.0 * self.paras.N - 1.0) / 6.0 * (self.paras.G ** 2)
#         # term3 = self.paras.S * self.paras.global_lr * (self.paras.N ** 2) * (self.paras.G ** 2)
#         # term4 = 4 * (self.paras.S ** 2) * (self.paras.global_lr ** 2) * (self.paras.N ** 2) * (
#         #     self.paras.G ** 2) / (self.num_users - 1)
#         # alpha = term1 + term2 + term3 - term4
#         # beta = 4 * (self.paras.S ** 2) * (self.paras.global_lr ** 2) * (self.paras.N ** 2) * (
#         #     self.paras.G ** 2) / max(self.num_users - 1, 1)
#         # total_users = torch.clamp(total_users, min=1.0)
#         # # self.global_loss_norm = float(self.global_loss_norm[0]) if isinstance(self.global_loss_norm, (list, tuple)) else float(self.global_loss_norm)
#         # self.global_loss_norm = float(self.global_loss_norm[0] if isinstance(self.global_loss_norm, (list, tuple)) else self.global_loss_norm)
#         # gv = torch.relu(-(self.paras.global_lr ** 2) * float(self.global_loss_norm)
#         #                 + (alpha + beta / total_users - self.sce.eta_max))
#         return bw_error

#     def _compute_resource_allocation(self, z, comp_ratios, fmax_per_user):
#         p_floor, g_floor = 0.1, 0.1
#         fmax = torch.clamp(fmax_per_user, min=0.0)
#         sel = z
#         nsel = 1.0 - sel
#         r = comp_ratios
#         fp_base = p_floor * fmax * sel
#         fg_base = g_floor * fmax * sel
#         remain = (fmax - fp_base - fg_base).clamp_min(0.0)
#         fp_sel = fp_base + remain * r * sel
#         fg_sel = fg_base + remain * (1.0 - r) * sel
#         fp_nsel = fmax * nsel
#         fg_nsel = torch.zeros_like(fmax)
#         f_p = fp_sel + fp_nsel
#         f_g = fg_sel + fg_nsel
#         return f_p, f_g

#     def forward(self, system_state):
#         device = next(self.parameters()).device
#         system_state = system_state.to(device)
#         batch_size = system_state.shape[0]
#         fmax_per_user = self._expand_fmax(batch_size, device)
#         rho_all = self.meta(system_state)

#         z = torch.zeros(batch_size, self.num_users, device=device)
#         B = torch.zeros(batch_size, self.num_users, device=device)
#         lambda_1 = torch.ones(batch_size, 1, device=device) * 0.1
#         lambda_2 = torch.ones(batch_size, 1, device=device) * 0.1
#         all_decisions = []

#         for layer_idx in range(self.num_layers):
#             rho_layer = rho_all[:, layer_idx, :]
#             rho_bw = rho_layer[:, 0:1]
#             current_total_bw = torch.sum(B, dim=1, keepdim=True)
#             remaining_bw = self.total_bandwidth - current_total_bw
#             bw_utilization = current_total_bw / (self.total_bandwidth + 1e-8)
#             total_selected_users = torch.sum(z, dim=1, keepdim=True)
#             new_z, bw_weights, comp_ratios = [], [], []

#             for user_idx in range(self.num_users):
#                 # other_bw = current_total_bw - B[:, user_idx:user_idx + 1]
#                 # other_z = total_selected_users - z[:, user_idx:user_idx + 1]
#                 input_features = system_state[:, user_idx:user_idx + 1]
#                 # input_features = torch.cat([
#                 #     other_bw,
#                 #     other_z,
#                 #     bw_utilization,
#                 #     remaining_bw / (self.total_bandwidth + 1e-8),
#                 #     lambda_1,
#                 #     lambda_2,
#                 #     system_state[:, user_idx:user_idx + 1]
#                 # ], dim=-1)
#                 z_user, bw_weight, comp_r = self.user_nets[user_idx](input_features)
#                 new_z.append(z_user)
#                 bw_weights.append(bw_weight)
#                 comp_ratios.append(comp_r)

#             z = torch.cat(new_z, dim=1)
#             bw_weights = torch.cat(bw_weights, dim=1)
#             comp_ratios = torch.cat(comp_ratios, dim=1)

#             # 带宽分配
#             active_weights = bw_weights * z
#             sum_weights = torch.sum(active_weights, dim=1, keepdim=True).clamp(min=1e-8)
#             normalized_weights = active_weights / sum_weights
#             B = normalized_weights * self.total_bandwidth

#             # 计算资源
#             f_p, f_g = self._compute_resource_allocation(z, comp_ratios, fmax_per_user)

#             # 约束
#             total_users = torch.sum(z, dim=1, keepdim=True)
#             bw_error = self._compute_constraint_violations(z, B, total_users)

#             # λ 更新
#             lambda_1 = torch.relu(lambda_1 + rho_bw * bw_error)
#             # lambda_1 = (1 - 0.1) * lambda_1 + 0.1 * torch.relu(lambda_1 + rho_bw * bw_error)
#             # lambda_2 = (0.98) * lambda_2 + rho_en * energy_violation
#             # lambda_2 = torch.clamp(lambda_2, 0, 10)

#             all_decisions.append((
#                 z.clone(), B.clone(), f_p.clone(), f_g.clone(),
#                 lambda_1.clone(), rho_bw.clone()
#             ))

#         return all_decisions


# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# # ------------------ MetaController ------------------
# class MetaController(nn.Module):
#     def __init__(self, state_dim=20, hidden=64, num_layers=50):
#         super().__init__()
#         self.num_layers = num_layers
#         self.net = nn.Sequential(
#             nn.Linear(state_dim, hidden),
#             nn.ReLU(),
#             nn.Linear(hidden, hidden),
#             nn.ReLU(),
#             nn.Linear(hidden, num_layers * 1)
#         )

#     def forward(self, state: torch.Tensor):
#         rho_raw = self.net(state)
#         # rho = torch.sigmoid(rho_raw).view(-1, self.num_layers, 1)
#         rho = F.softplus(rho_raw) + 1e-6
#         rho = rho.view(-1, self.num_layers, 1)
#         rho = torch.clamp(rho, max=5)
#         return rho


# # ------------------ UserUpdateNet ------------------
# class UserUpdateNet(nn.Module):
#     def __init__(self, input_dim=1, hidden_dim=64):
#         super().__init__()
#         self.fc1 = nn.Linear(input_dim, hidden_dim)
#         self.ln1 = nn.LayerNorm(hidden_dim)
#         self.fc2 = nn.Linear(hidden_dim, hidden_dim)
#         self.ln2 = nn.LayerNorm(hidden_dim)
#         self.fc3 = nn.Linear(hidden_dim, hidden_dim)
#         self.ln3 = nn.LayerNorm(hidden_dim)

#         self.z_head = nn.Linear(hidden_dim, 1)
#         self.bw_weight_head = nn.Linear(hidden_dim, 1)
#         self.compute_ratio_head = nn.Linear(hidden_dim, 1)
#         self._initialize_weights()

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.constant_(m.bias, 0)

#     def forward(self, x):
#         out = F.relu(self.ln1(self.fc1(x)))
#         residual = out
#         out = F.relu(self.ln2(self.fc2(out)))
#         out = F.relu(self.ln3(self.fc3(out))) + residual
#         z_prob = torch.sigmoid(self.z_head(out))
#         z_hard = (z_prob > 0.5).float()
#         z_out = z_hard - z_prob.detach() + z_prob
#         bw_weight = torch.sigmoid(self.bw_weight_head(out)) + 0.1
#         comp_ratio = torch.sigmoid(self.compute_ratio_head(out))
#         return z_out, bw_weight, comp_ratio


# # ------------------ DeepUnfoldedPDDMeta ------------------
# class DeepUnfoldedPDDMeta(nn.Module):
#     def __init__(self, sce, paras, fmax, num_layers, B_max, hidden_dim=32):
#         super().__init__()
#         self.num_users = sce.clients
#         self.num_layers = num_layers
#         self.total_bandwidth = B_max
#         self.sce = sce
#         self.paras = paras
#         self.fmax = fmax
#         self.user_nets = nn.ModuleList([
#             UserUpdateNet(input_dim=1, hidden_dim=hidden_dim)
#             for _ in range(self.num_users)
#         ])
#         self.meta = MetaController(state_dim=20, hidden=64, num_layers=num_layers)
#         self.grad_clip_value = 0.5

#         if isinstance(self.fmax, (float, int)):
#             self.register_buffer("per_user_fmax", torch.tensor(float(self.fmax)))
#         else:
#             pf = torch.as_tensor(self.fmax, dtype=torch.float32)
#             assert pf.numel() == self.num_users
#             self.register_buffer("per_user_fmax", pf)

#     def clip_gradients(self):
#         torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip_value)

#     def _expand_fmax(self, batch_size, device):
#         if self.per_user_fmax.ndim == 0:
#             return self.per_user_fmax.view(1, 1).expand(batch_size, self.num_users).to(device)
#         return self.per_user_fmax.unsqueeze(0).expand(batch_size, -1).to(device)

#     def _compute_constraint_violations(self, z, B, total_users):
#         bw_error = torch.sum(B, dim=1, keepdim=True) - self.total_bandwidth
#         # term1 = (self.paras.S ** 2 / self.num_users) * self.paras.H * (
#         #     self.paras.r_max - (self.paras.r_a + self.paras.r_b) / 2.0
#         # ) * (self.paras.W ** 2)
#         # term2 = (self.paras.S ** 2) * (self.paras.global_lr ** 2) * self.paras.N * (self.paras.N - 1.0) * (
#         #     2.0 * self.paras.N - 1.0) / 6.0 * (self.paras.G ** 2)
#         # term3 = self.paras.S * self.paras.global_lr * (self.paras.N ** 2) * (self.paras.G ** 2)
#         # term4 = 4 * (self.paras.S ** 2) * (self.paras.global_lr ** 2) * (self.paras.N ** 2) * (
#         #     self.paras.G ** 2) / (self.num_users - 1)
#         # alpha = term1 + term2 + term3 - term4
#         # beta = 4 * (self.paras.S ** 2) * (self.paras.global_lr ** 2) * (self.paras.N ** 2) * (
#         #     self.paras.G ** 2) / max(self.num_users - 1, 1)
#         # total_users = torch.clamp(total_users, min=1.0)
#         # gv = torch.relu(-(self.paras.global_lr ** 2) * float(self.global_loss_norm)
#         #                 + (alpha + beta / total_users - self.sce.eta_max))
#         return bw_error

#     def _compute_resource_allocation(self, z, comp_ratios, fmax_per_user):
#         p_floor, g_floor = 0.1, 0.1
#         fmax = torch.clamp(fmax_per_user, min=0.0)
#         sel = z
#         nsel = 1.0 - sel
#         r = comp_ratios
#         fp_base = p_floor * fmax * sel
#         fg_base = g_floor * fmax * sel
#         remain = (fmax - fp_base - fg_base).clamp_min(0.0)
#         fp_sel = fp_base + remain * r * sel
#         fg_sel = fg_base + remain * (1.0 - r) * sel
#         fp_nsel = fmax * nsel
#         fg_nsel = torch.zeros_like(fmax)
#         f_p = fp_sel + fp_nsel
#         f_g = fg_sel + fg_nsel
#         return f_p, f_g

#     def forward(self, system_state):
#         device = next(self.parameters()).device
#         system_state = system_state.to(device)
#         batch_size = system_state.shape[0]
#         fmax_per_user = self._expand_fmax(batch_size, device)
#         rho_all = self.meta(system_state)

#         z = torch.zeros(batch_size, self.num_users, device=device)
#         B = torch.zeros(batch_size, self.num_users, device=device)
#         lambda_1 = torch.ones(batch_size, 1, device=device) * 0.1
#         # lambda_2 = torch.ones(batch_size, 1, device=device) * 0.1
#         all_decisions = []

#         for layer_idx in range(self.num_layers):
#             rho_layer = rho_all[:, layer_idx, :]
#             rho_bw = rho_layer[:, 0:1]
#             current_total_bw = torch.sum(B, dim=1, keepdim=True)
#             remaining_bw = self.total_bandwidth - current_total_bw
#             bw_utilization = current_total_bw / (self.total_bandwidth + 1e-8)
#             total_selected_users = torch.sum(z, dim=1, keepdim=True)
#             new_z, bw_weights, comp_ratios = [], [], []

#             for user_idx in range(self.num_users):
#                 input_features = system_state[:, user_idx:user_idx + 1]
#                 # other_bw = current_total_bw - B[:, user_idx:user_idx + 1]
#                 # other_z = total_selected_users - z[:, user_idx:user_idx + 1]
#                 # input_features = torch.cat([
#                 #     other_bw,
#                 #     other_z,
#                 #     bw_utilization,
#                 #     remaining_bw / (self.total_bandwidth + 1e-8),
#                 #     lambda_1,
#                 #     lambda_2,
#                 #     system_state[:, user_idx:user_idx + 1]
#                 # ], dim=-1)
#                 z_user, bw_weight, comp_r = self.user_nets[user_idx](input_features)
#                 new_z.append(z_user)
#                 bw_weights.append(bw_weight)
#                 comp_ratios.append(comp_r)

#             z = torch.cat(new_z, dim=1)
#             bw_weights = torch.cat(bw_weights, dim=1)
#             comp_ratios = torch.cat(comp_ratios, dim=1)

#             # 带宽分配
#             active_weights = bw_weights * z
#             sum_weights = torch.sum(active_weights, dim=1, keepdim=True).clamp(min=1e-8)
#             normalized_weights = active_weights / sum_weights
#             B = normalized_weights * self.total_bandwidth

#             # 计算资源
#             f_p, f_g = self._compute_resource_allocation(z, comp_ratios, fmax_per_user)

#             # 约束
#             total_users = torch.sum(z, dim=1, keepdim=True)
#             bw_error = self._compute_constraint_violations(z, B, total_users)

#             # 稳定的 λ 更新
#             lambda_1 = torch.relu(lambda_1 + rho_bw * bw_error)
#             # lambda_2 = torch.relu(lambda_2 + rho_en * global_violation)

#             all_decisions.append((
#                 z.clone(), B.clone(), f_p.clone(), f_g.clone(),
#                 lambda_1.clone(), rho_bw.clone()
#             ))

#         return all_decisions


import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------ MetaController ------------------
class MetaController(nn.Module):
    def __init__(self, state_dim=20, hidden=64, num_layers=50):
        super().__init__()
        self.num_layers = num_layers
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_layers * 1)
        )

    def forward(self, state: torch.Tensor):
        rho_raw = self.net(state)  # [B, num_layers]
        # 稳定：rho ∈ (0, 0.1)
        rho = torch.sigmoid(rho_raw) * 1.1
        rho = rho.view(-1, self.num_layers, 1)
        return rho


# ------------------ UserUpdateNet ------------------
class UserUpdateNet(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)

        self.z_head = nn.Linear(hidden_dim, 1)
        self.bw_weight_head = nn.Linear(hidden_dim, 1)
        self.compute_ratio_head = nn.Linear(hidden_dim, 1)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        nn.init.constant_(self.z_head.bias, 1.0)
        nn.init.constant_(self.bw_weight_head.bias, 0.5)



    def forward(self, x):
        out = F.relu(self.ln1(self.fc1(x)))
        residual = out
        out = F.relu(self.ln2(self.fc2(out)))
        out = F.relu(self.ln3(self.fc3(out))) + residual

        z_prob = torch.sigmoid(self.z_head(out))
        # 训练更稳：soft；推理用 hard
        if self.training:
            z_out = z_prob
        else:
            z_out = (z_prob > 0.6).float()

        bw_weight = torch.sigmoid(self.bw_weight_head(out)) + 0.1
        comp_ratio = torch.sigmoid(self.compute_ratio_head(out))
        return z_out, bw_weight, comp_ratio


# ------------------ DeepUnfoldedPDDMeta ------------------
class DeepUnfoldedPDDMeta(nn.Module):

    def __init__(self, sce, paras, fmax, num_layers, B_max, hidden_dim=32):
        super().__init__()
        self.num_users = sce.clients
        self.num_layers = num_layers
        self.total_bandwidth = B_max
        self.sce = sce
        self.paras = paras
        self.fmax = fmax

        # input_dim: 6
        self.user_nets = nn.ModuleList([
            UserUpdateNet(input_dim=6, hidden_dim=hidden_dim)
            for _ in range(self.num_users)
        ])

        self.meta = MetaController(state_dim=20, hidden=64, num_layers=num_layers)
        self.grad_clip_value = 0.5

        if isinstance(self.fmax, (float, int)):
            self.register_buffer("per_user_fmax", torch.tensor(float(self.fmax)))
        else:
            pf = torch.as_tensor(self.fmax, dtype=torch.float32)
            assert pf.numel() == self.num_users
            self.register_buffer("per_user_fmax", pf)

    def clip_gradients(self):
        torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip_value)

    def _expand_fmax(self, batch_size, device):
        if self.per_user_fmax.ndim == 0:
            return self.per_user_fmax.view(1, 1).expand(batch_size, self.num_users).to(device)
        return self.per_user_fmax.unsqueeze(0).expand(batch_size, -1).to(device)

    def _compute_constraint_violations(self, z, B, total_users):
        bw_error = (torch.sum(B, dim=1, keepdim=True) - self.total_bandwidth) / (self.total_bandwidth + 1e-8)
        return bw_error

    def _compute_resource_allocation(self, z, comp_ratios, fmax_per_user):
        p_floor, g_floor = 0.055, 0.055
        fmax = torch.clamp(fmax_per_user, min=0.0)
        sel = z
        nsel = 1.0 - sel
        r = comp_ratios

        fp_base = p_floor * fmax * sel
        fg_base = g_floor * fmax * sel
        remain = (fmax - fp_base - fg_base).clamp_min(0.0)

        fp_sel = fp_base + remain * r * sel
        fg_sel = fg_base + remain * (1.0 - r) * sel

        fp_nsel = fmax * nsel
        fg_nsel = torch.zeros_like(fmax)

        f_p = fp_sel + fp_nsel
        f_g = fg_sel + fg_nsel
        return f_p, f_g

    def forward(self, system_state):
        device = next(self.parameters()).device
        system_state = system_state.to(device)
        batch_size = system_state.shape[0]
        fmax_per_user = self._expand_fmax(batch_size, device)

        # rho: [B, L, 1]
        rho_all = self.meta(system_state)

        z = torch.zeros(batch_size, self.num_users, device=device)
        B = torch.zeros(batch_size, self.num_users, device=device)
        lambda_1 = torch.ones(batch_size, 1, device=device) * 0.1

        all_decisions = []

        for layer_idx in range(self.num_layers):
            rho_layer = rho_all[:, layer_idx, :]   # [B, 1]
            rho_bw = rho_layer[:, 0:1]             # [B, 1]

            current_total_bw = torch.sum(B, dim=1, keepdim=True)                       # [B,1]
            remaining_bw = self.total_bandwidth - current_total_bw                     # [B,1]
            bw_utilization = current_total_bw / (self.total_bandwidth + 1e-8)          # [B,1]
            total_selected_users = torch.sum(z, dim=1, keepdim=True)                    # [B,1]

            new_z, bw_weights, comp_ratios = [], [], []

            for user_idx in range(self.num_users):
                # ======= 关键：把 λ 和全局资源状态喂回 user net（primal/dual 联动） =======
                input_features = torch.cat([
                    bw_utilization,                                  # 1
                    remaining_bw / (self.total_bandwidth + 1e-8),     # 1
                    total_selected_users / (self.num_users + 1e-8),   # 1
                    lambda_1,                                         # 1
                    system_state[:, user_idx:user_idx + 1],           # 1
                    rho_bw                                            # 1
                ], dim=-1)  # -> [B, 6]

                z_user, bw_weight, comp_r = self.user_nets[user_idx](input_features)
                new_z.append(z_user)
                bw_weights.append(bw_weight)
                comp_ratios.append(comp_r)

            z = torch.cat(new_z, dim=1)                 # [B, U]
            bw_weights = torch.cat(bw_weights, dim=1)   # [B, U]
            comp_ratios = torch.cat(comp_ratios, dim=1) # [B, U]

            # 带宽分配
            active_weights = bw_weights * z
            sum_weights = torch.sum(active_weights, dim=1, keepdim=True).clamp(min=1e-8)
            normalized_weights = active_weights / sum_weights
            B = normalized_weights * self.total_bandwidth

            # 计算资源
            f_p, f_g = self._compute_resource_allocation(z, comp_ratios, fmax_per_user)

            # 约束
            total_users = torch.sum(z, dim=1, keepdim=True)
            bw_error = self._compute_constraint_violations(z, B, total_users)

            lambda_new = torch.relu(lambda_1 + rho_bw * bw_error)
            eta = 0.01  # 阻尼系数（0.1~0.3常用）
            lambda_1 = (1 - eta) * lambda_1 + eta * lambda_new
            lambda_1 = torch.clamp(lambda_1, 0.0, 10.0)

            all_decisions.append((
                z.clone(), B.clone(), f_p.clone(), f_g.clone(),
                lambda_1.clone(), rho_bw.clone()
            ))

        return all_decisions
