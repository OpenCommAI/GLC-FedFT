import argparse, json, copy
import numpy as np
import torch
import random
from dotdic import DotDic
import os
import math
import matplotlib.pyplot as plt
from pandas import DataFrame


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# 设置种子
set_all_seeds(42)


def generate_channel_gains(num_users, max_distance):
    # 距离：均匀采样 [10 m, max_distance]
    distances = torch.rand(num_users) * (max_distance - 10.0) + 10.0
    distances_km = distances / 1000.0

    # UMa：PL(dB)=128.1+37.6*log10(d[km])
    path_loss_dB = 128.1 + 37.6 * torch.log10(distances_km)
    path_loss_linear = 10.0 ** (path_loss_dB / 10.0)
    large_scale_gain = 1.0 / path_loss_linear  # 线性功率增益

    # Rayleigh 振幅：sqrt(-2 ln U)
    U = torch.rand(num_users) + 1e-8
    rayleigh = torch.sqrt(-2.0 * torch.log(U))

    channel_gains = torch.sqrt(large_scale_gain) * rayleigh * 1e3
    channel_gains = torch.clamp(channel_gains, 1e-3)
    return channel_gains


def calculate_user_delay(z_k, B_k, system_state_k, sce, paras, f_g_k, eps=1e-12):
    # 下行（数据分发）等分带宽
    allocation_B = sce.max_bandwidth / sce.clients

    # 下行
    R_dp_k = allocation_B * torch.log2(
        1 + (sce.P_dp * system_state_k * system_state_k) / (sce.N_dp * allocation_B + eps)
    )
    dp_delay_k = 8 * 1e6 * sce.glo_bit / (R_dp_k + eps)

    # 本地计算（仅 z=1 有效）
    comp_delay_k = z_k * paras.N * sce.c_k * sce.d_k / (1e9 * f_g_k + eps)

    # 上行（仅 z=1 有效）
    R_up_k = B_k * torch.log2(
        1 + (sce.P_up * system_state_k * system_state_k) / (sce.N_up * B_k + eps)
    )
    up_delay_k = z_k * 8 * 1e6 * sce.glo_bit / (R_up_k + eps)

    delay_k = dp_delay_k + comp_delay_k + up_delay_k
    return delay_k


def calculate_total_delay(z, B, system_state, sce, paras, fmax, R_ac, f_p, f_g, eps=1e-12,
                          use_softmax_max=True, gamma=2.0):
    """
    系统目标：min softmax_k delay_k  (用 LogSumExp 近似 max，可通过开关改回硬 max)
    """
    delays_list = []
    for k in range(sce.clients):
        allocation_B = sce.max_bandwidth / sce.clients
        R_dp_k = allocation_B * torch.log2(
            1 + (sce.P_dp * system_state[k] * system_state[k]) / (sce.N_dp * allocation_B + eps)
        )
        dp_delay_k = 8 * 1e6 * sce.glo_bit / (R_dp_k + eps)

        comp_delay_k = z[k] * paras.N * sce.c_k * sce.d_k / (1e9 * f_g[k] + eps)

        R_up_k = B[k] * torch.log2(
            1 + (sce.P_up * system_state[k] * system_state[k]) / (sce.N_up * B[k] + eps)
        )
        up_delay_k = z[k] * 8 * 1e6 * sce.glo_bit / (R_up_k + eps)

        delay_k = dp_delay_k + comp_delay_k + up_delay_k
        delays_list.append(delay_k)

    # 延迟集合 -> 标量目标
    D = torch.stack(delays_list)  # [U]
    if use_softmax_max:
        # 软最大： (1/gamma) * log sum exp(gamma * d_k)
        total_delay = (1.0 / gamma) * torch.logsumexp(gamma * D, dim=0)
    else:
        total_delay = torch.max(D)
    return total_delay


def optimal_fg_given_budget(z_k, paras, sce, k, fmax_k):
    """
    返回: f_p_k, f_g_k_star
    - 先保留 PS 底座 f_p_min
    - 再对 comp_delay + energy 惩罚做闭式最优 f_g^*
    - 最后截断到预算
    """
    # 读取/默认参数
    kappa = 1e-27  # κ: 越大越节能
    p_floor = 0.4286 # Selected CPU target: small 42.86%, LoRA 57.14%
    g_floor = 0.17    # 可为0，保底

    f_p_min = p_floor * fmax_k
    f_g_min = g_floor * fmax_k

    # 可用给本地的预算
    fg_budget = max(fmax_k - f_p_min, 0.0)

    if z_k <= 0.5:
        # The personal model is the only compute task on a nonparticipant.
        return fmax_k, 0.0

    # a/f_g + b f_g^3 的参数 a,b
    a = (paras.N * sce.c_k * sce.d_k) / 1e9
    b = kappa

    # 闭式最优（不考虑边界）
    if b <= 0:
        fg_star_unclipped = fg_budget
    else:
        fg_star_unclipped = (a / (3.0 * b)) ** 0.25

    # 应用边界：至少底座、不能超过预算
    f_g_star = max(f_g_min, min(fg_star_unclipped, fg_budget))
    return f_p_min, f_g_star


def golden_section_min(f, lo, hi, iters=60, tol=1e-9):
    if hi <= lo + tol:
        xm = 0.5 * (lo + hi)
        return xm, f(xm)

    phi = (1 + 5**0.5) / 2
    r = 2 - phi
    x1 = lo + r * (hi - lo)
    x2 = hi - r * (hi - lo)
    f1 = f(x1)
    f2 = f(x2)
    for _ in range(iters):
        if hi - lo < tol:
            break
        if f1 > f2:
            lo = x1
            x1 = x2
            f1 = f2
            x2 = hi - r * (hi - lo)
            f2 = f(x2)
        else:
            hi = x2
            x2 = x1
            f2 = f1
            x1 = lo + r * (hi - lo)
            f1 = f(x1)
    xm = 0.5 * (lo + hi)
    return xm, f(xm)


def solve_subproblem(system_state_k, k, z_all, B_all,
                     lambda1, lambda2, lambda3, rho1, rho2, rho3,
                     paras, sce, fmax_vec, z_min):
    """
    第 k 用户子问题，包含 3 个不等式约束的惩罚：
        g1: total_bw - Bmax <= 0
        g2: alpha + beta / sum(z) - eta_max <= 0
        g3: z_min - sum(z) <= 0   (至少选 z_min 个用户)
    并使用闭式 f_g 分配。
    """
    U = sce.clients
    Bmax = float(sce.max_bandwidth)

    other_bw = sum(B_all[j] for j in range(U) if j != k and z_all[j] > 0.5)
    z_sum_others = sum(z_all[j] for j in range(U) if j != k)

    fmax_k = float(fmax_vec[k])

    def pick_fg(z_k):
        f_p_k, f_g_k = optimal_fg_given_budget(z_k, paras, sce, k, fmax_k)
        return f_p_k, f_g_k

    def user_cost(z_k, B_k):
        # 先根据 z_k 自行决定 f_p/f_g
        f_p_k, f_g_k = pick_fg(z_k)

        # 时延
        delay_k = calculate_user_delay(z_k, B_k, system_state_k, sce, paras, f_g_k)

        # g1: 带宽
        total_bw = other_bw + (B_k if z_k > 0.5 else 0.0)
        bw_residual = total_bw - Bmax

        # g2: 能效 surrogate
        term1 = (paras.S**2 / U) * paras.H * (paras.r_max - (paras.r_a + paras.r_b) / 2.0) * (paras.W**2)
        term2 = (paras.S**2) * (paras.global_lr**2) * paras.N * (paras.N - 1.0) * (2.0 * paras.N - 1.0) / 6.0 * (paras.G**2)
        term3 = paras.S * paras.global_lr * (paras.N**2) * (paras.G**2) / 12.0
        term4 = 4.0 * (paras.S**2) * (paras.global_lr**2) * (paras.N**2) * (paras.G**2) / max(U - 1, 1)
        alpha = term1 + term2 + term3 - term4
        beta  = 4.0 * (paras.S**2) * (paras.global_lr**2) * (paras.N**2) * (paras.G**2) / max(U - 1, 1)
        zsum = max(float(z_sum_others + z_k), 1.0)
        srv_residual = alpha + beta / zsum - sce.eta_max

        # g_comp: z_k f_g_k + f_p_k <= fmax_k
        comp_residual = z_k * f_g_k + f_p_k - fmax_k

        # g3: 至少选择 z_min
        z_need_residual = z_min - (z_sum_others + z_k)

        # 仅惩罚正违反
        bw_pos   = max(bw_residual, 0.0)
        srv_pos  = max(srv_residual, 0.0)
        comp_pos = max(comp_residual, 0.0)
        need_pos = max(z_need_residual, 0.0)

        # 目标 = 延迟 + 约束惩罚 + CPU 动态能耗
        cost = delay_k
        cost += lambda1 * bw_pos  + 0.5 * rho1 * (bw_pos  ** 2)
        cost += lambda2 * srv_pos + 0.5 * rho2 * (srv_pos ** 2)
        cost += lambda3 * need_pos+ 0.5 * rho3 * (need_pos** 2)
        cost += 10.0 * (comp_pos ** 2)

        # CPU 动态能耗显式计入（不改变闭式性质）
        kappa = 1e-27
        cost += kappa * (pick_fg(1)[1] ** 3) * z_k
        return cost

    best_cost = float('inf')
    best_solution = (0, 0.0, 0.0, 0.0)  # (z, B, f_g, f_p)

    for z_cand in [0, 1]:
        if z_cand == 0:
            c = user_cost(0, 0.0)
            if c < best_cost:
                best_cost = c
                f_p_k, f_g_k = pick_fg(0)
                best_solution = (0, 0.0, f_g_k, f_p_k)
        else:
            available_bw = max(Bmax - other_bw, 0.0)
            if available_bw <= 0.0:
                c = user_cost(1, 0.0)
                if c < best_cost:
                    best_cost = c
                    f_p_k, f_g_k = pick_fg(1)
                    best_solution = (1, 0.0, f_g_k, f_p_k)
            else:
                B_lo, B_hi = 0.0, min(available_bw, Bmax)
                def obj(B_val): return user_cost(1, B_val)
                try:
                    B_opt, _ = golden_section_min(obj, B_lo, B_hi)
                    c = obj(B_opt)
                    if c < best_cost:
                        best_cost = c
                        f_p_k, f_g_k = pick_fg(1)
                        best_solution = (1, B_opt, f_g_k, f_p_k)
                except Exception:
                    B_half = 0.5 * available_bw
                    c = obj(B_half)
                    if c < best_cost:
                        best_cost = c
                        f_p_k, f_g_k = pick_fg(1)
                        best_solution = (1, B_half, f_g_k, f_p_k)

    return best_solution


def train_pdd(paras, sce, fmax, R_ac):
    fixed_system_state = generate_channel_gains(sce.clients, sce.max_distance)
    print(f"固定信道状态")

    # 至少参与人数
    z_min = 5
    z_min = min(z_min, sce.clients)

    # 初始化
    z  = [1] * sce.clients
    B  = [sce.max_bandwidth / sce.clients] * sce.clients
    f_g = [fmax[i] * 0.07 for i in range(sce.clients)]
    f_p = [fmax[i] * 0.07 for i in range(sce.clients)]

    # 对偶 & 惩罚系数
    lambda1 = 0.1
    lambda2 = 0.1
    lambda3 = 0.1
    rho1, rho2, rho3 = 7, 7, 7
    rho_increase = 1.02     
    rho_max = 10.0           
    eta_dual = 0.001         # 对偶学习率（越小越慢）

    # 持续违反计数
    bw_bad = srv_bad = need_bad = 0

    # 原始变量阻尼（越小越慢）
    tau = 0.005

    # Keep the original execution limits independent of the new candidate split.
    selected_lora_cap = 0.80
    selected_personal_floor = 0.20

    # 信任域限速器：每轮最大改变量（越小越慢）
    deltaB_max   = 0.2 * float(sce.max_bandwidth)
    deltaf_max_g = 0.2 * float(np.max(fmax))
    deltaf_max_p = 0.2 * float(np.max(fmax))

    def clip_step(old, new, max_step):
        diff = new - old
        if diff >  max_step: new = old + max_step
        if diff < -max_step: new = old - max_step
        return new

    total_delay_hist, iter_hist = [], []
    print("开始 PDD 优化...")
    U = sce.clients
    term1 = (paras.S**2 / U) * paras.H * (paras.r_max - (paras.r_a + paras.r_b) / 2.0) * (paras.W**2)
    term2 = (paras.S**2) * (paras.global_lr**2) * paras.N * (paras.N - 1.0) * (2.0 * paras.N - 1.0) / 6.0 * (paras.G**2)
    term3 = paras.S * paras.global_lr * (paras.N**2) * (paras.G**2) / 12.0
    term4 = 4.0 * (paras.S**2) * (paras.global_lr**2) * (paras.N**2) * (paras.G**2) / max(U - 1, 1)
    alpha_const = term1 + term2 + term3 - term4
    beta_const  = 4.0 * (paras.S**2) * (paras.global_lr**2) * (paras.N**2) * (paras.G**2) / max(U - 1, 1)

    for outer in range(paras.outer_iters):
        system_state = fixed_system_state

        for k in range(sce.clients):
            z_k, B_k, f_g_k, f_p_k = solve_subproblem(
                system_state[k], k, z, B,
                lambda1, lambda2, lambda3, rho1, rho2, rho3,
                paras, sce, fmax, z_min
            )
            z[k] = z_k
            B_new = (1 - tau) * B[k] + tau * B_k
            B[k] = clip_step(B[k], B_new, deltaB_max)
            if z_k > 0.5:
                f_g_new = min((1 - tau) * f_g[k] + tau * f_g_k, selected_lora_cap * fmax[k])
                f_p_new = max((1 - tau) * f_p[k] + tau * f_p_k, selected_personal_floor * fmax[k])
                f_g[k] = clip_step(f_g[k], f_g_new, deltaf_max_g)
                f_p[k] = clip_step(f_p[k], f_p_new, deltaf_max_p)
            else:
                # Apply the full local-only allocation immediately, without damping.
                f_g[k], f_p[k] = 0.0, fmax[k]

        # 违反量
        total_bw = sum(B[i] for i in range(sce.clients) if z[i] > 0.5)
        bw_violation = total_bw - sce.max_bandwidth

        total_users = sum(z)
        total_users = max(total_users, 0.0)

        srv_residual = alpha_const + beta_const / max(total_users, 1.0) - sce.eta_max
        need_residual = z_min - total_users

        # —— 对偶更新：仅正违反 + 非负投影 + ★慢更新 —— #
        bw_pos   = max(bw_violation, 0.0)
        srv_pos  = max(srv_residual, 0.0)
        need_pos = max(need_residual, 0.0)

        lambda1 = max(0.0, lambda1 + eta_dual * rho1 * bw_pos)
        lambda2 = max(0.0, lambda2 + eta_dual * rho2 * srv_pos)
        lambda3 = max(0.0, lambda3 + eta_dual * rho3 * need_pos)

        lambda1 = min(lambda1, 10.0)
        lambda2 = min(lambda2, 10.0)
        lambda3 = min(lambda3, 10.0)

        # —— 惩罚因子自适应（更温和）—— #
        if bw_pos   > 0.02 * sce.max_bandwidth: bw_bad   += 1
        else:                                   bw_bad    = 0
        if srv_pos  > 0.05:                     srv_bad  += 1
        else:                                   srv_bad   = 0
        if need_pos > 0.05:                     need_bad += 1
        else:                                   need_bad  = 0

        if bw_bad   >= 3: rho1 = min(rho1 * rho_increase, rho_max); bw_bad = 0
        if srv_bad  >= 3: rho2 = min(rho2 * rho_increase, rho_max); srv_bad = 0
        if need_bad >= 3: rho3 = min(rho3 * rho_increase, rho_max); need_bad = 0

        # 目标
        delay = calculate_total_delay(z, B, system_state, sce, paras, fmax, R_ac, f_p, f_g,
                                      use_softmax_max=True, gamma=2.0)
        total_delay_hist.append(float(delay))
        iter_hist.append(outer)

        if outer % 5 == 0:
            print(f"[{outer:03d}] delay={float(delay):.6f} | users={int(total_users)} (z_min={z_min}) | "
                  f"BW used={total_bw:.4f}/{sce.max_bandwidth} | "
                  f"g1(bw)={bw_violation:.6f} | g2(srv)={srv_residual:.6f} | g3(need)={need_residual:.6f} | "
                  f"λ=({lambda1:.3f},{lambda2:.3f},{lambda3:.3f})  ρ=({rho1:.2f},{rho2:.2f},{rho3:.2f})")

    return iter_hist, total_delay_hist


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-c1', '--config_path1', type=str, default='Config/config_1.json')
    parser.add_argument('-c2', '--config_path2', type=str, default='Config/config_2.json')
    parser.add_argument('-n', '--ntrials', type=int, default=1)
    args = parser.parse_args()

    sce = DotDic(json.load(open(args.config_path1, 'r')))
    paras = DotDic(json.load(open(args.config_path2, 'r')))

    fmax = np.random.randint(sce.f_min, sce.f_max, sce.clients)
    R_ac = np.round(10 + (fmax - 1) * 1.5).astype(int)

    numbers, E2E_delay = train_pdd(copy.deepcopy(paras), copy.deepcopy(sce), fmax, R_ac)
    df1 = DataFrame({'number': numbers, 'value': E2E_delay})
    df1.to_excel('PDD_delay.xlsx',  index=False)

    plt.figure()
    plt.plot(numbers, E2E_delay, label='E2E delay')
    plt.xlabel('Outer Iterations')
    plt.ylabel('Delay')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig('loss2.png', dpi=300)
    plt.show()
    plt.close()
