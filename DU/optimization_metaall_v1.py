import numpy as np
import os

# Torch inspects visible GPUs while importing. On machines where NVML can see
# more GPUs than the CUDA runtime can initialize, leaving all GPUs visible can
# make import-time CUDA checks fail before this script selects cuda:0 below.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
import copy, json, argparse
from dotdic import DotDic
from unfolding_allnetwork import DeepUnfoldedPDD
from unfolding_allnetwork_meta import DeepUnfoldedPDDMeta
import torch.optim as optim
import random
import sys
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import CosineAnnealingLR
from pandas import DataFrame
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from LoRA_data import Fed_training
from LoRA_data import FedLoRATrainingSystem


import os, random, json
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

# 固定随机种子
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
com_round = 200
set_all_seeds(42)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

numbers = []
E2E_delay = []

# def generate_channel_gains(round_num, batch_size, num_users, max_distance):
#     """生成批次随机信道增益"""
#     distances = torch.rand(batch_size, num_users, device=device) * (max_distance - 10) + 10
#     distances_km = distances / 1000.0
#     path_loss_dB = 128.1 + 37.6 * torch.log10(distances_km)
#     path_loss_linear = 10 ** (path_loss_dB / 10.0)
#     large_scale_gain = 1.0 / path_loss_linear

#     rayleigh_fading = torch.sqrt(-2 * torch.log(torch.rand(batch_size, num_users, device=device) + 1e-8))
#     channel_gains = torch.sqrt(large_scale_gain) * rayleigh_fading * 1e3
#     channel_gains = torch.clamp(channel_gains, 1e-3)
#     return channel_gains

def generate_channel_gains(round_num, batch_size, num_users, max_distance, device=device):
    # 局部 generator，每轮不同但可复现
    g = torch.Generator(device=device)
    g.manual_seed(42 + round_num)

    # 生成随机距离
    distances = torch.rand(batch_size, num_users, device=device, generator=g) * (max_distance - 10) + 10
    distances_km = distances / 1000.0

    # 大尺度路径损耗
    path_loss_dB = 128.1 + 37.6 * torch.log10(distances_km)
    path_loss_linear = 10 ** (path_loss_dB / 10.0)
    large_scale_gain = 1.0 / path_loss_linear

    # Rayleigh 小尺度衰落
    rayleigh_fading = torch.sqrt(-2 * torch.log(torch.rand(batch_size, num_users, device=device, generator=g) + 1e-8))

    # 总信道增益
    channel_gains = torch.sqrt(large_scale_gain) * rayleigh_fading * 1e3
    channel_gains = torch.clamp(channel_gains, 1e-3)

    return channel_gains



def calculate_total_delay(z, B, system_state, sce, paras, fmax, R_ac, f_p, f_g, eps=1e-12):
    batch_size, num_users = z.shape
    eps = torch.tensor(eps, device=device)

    R_dp_list, dp_delay_list, comp_delay_list, R_up_list, up_delay_list, delays_list, comp_delay_list_l = [], [], [], [], [], [], []

    for k in range(num_users):
        allocation_B = sce.max_bandwidth / sce.clients

        R_dp_k = allocation_B * torch.log2(
            1 + (sce.P_dp * system_state[:, k] * system_state[:, k]) / (sce.N_dp * allocation_B + eps)
        )
        dp_delay_k = 1e6 * sce.glo_bit / (R_dp_k + eps)

        comp_delay_k = z[:, k] * paras.N * sce.c_k * sce.d_k / (1e9 * f_g[:, k] + eps)

        R_up_k = B[:, k] * torch.log2(
            1 + (sce.P_up * system_state[:, k] * system_state[:, k]) / (sce.N_up * B[:, k] + eps)
        )
        up_delay_k = z[:, k] * 1e6 * sce.glo_bit / (R_up_k + eps)

        comp_delay_k_l = paras.M * sce.s_k * 5 * sce.d_k / (1e9 * f_p[:, k] + eps)

        delay_k = torch.maximum(dp_delay_k + comp_delay_k+ up_delay_k, comp_delay_k_l)

        R_dp_list.append(R_dp_k)
        dp_delay_list.append(dp_delay_k)
        comp_delay_list.append(comp_delay_k)
        comp_delay_list_l.append(comp_delay_k_l)
        R_up_list.append(R_up_k)
        up_delay_list.append(up_delay_k)
        delays_list.append(delay_k)

    # 在GPU上堆叠
    R_dp = torch.stack(R_dp_list, dim=1)
    dp_delay = torch.stack(dp_delay_list, dim=1)
    comp_delay = torch.stack(comp_delay_list, dim=1)
    comp_delayl = torch.stack(comp_delay_list_l, dim=1)
    R_up = torch.stack(R_up_list, dim=1)
    up_delay = torch.stack(up_delay_list, dim=1)
    delays = torch.stack(delays_list, dim=1)

    total_delay = delays.max(dim=1).values
    return total_delay.mean(), comp_delay.mean(dim=0).tolist(), comp_delayl.mean(dim=0).tolist()

def soft_relu(x, eps=1e-6):
    return torch.nn.functional.softplus(x) + eps

def unsupervised_loss(system_state, user_decisions, sce, paras, fmax, R_ac):
    z, B, f_p, f_g, lambda_1, rou1 = user_decisions
    z = z.to(device)
    B = B.to(device)
    f_p = f_p.to(device)
    f_g = f_g.to(device)
    system_state = system_state.to(device)

    # =============== 1. delay ======================
    total_delay, comp_delay_g, comp_delay_l = calculate_total_delay(
        z, B, system_state, sce, paras, fmax, R_ac, f_p, f_g
    )

    # =============== 2. B约束 ===================
    total_bw = torch.sum(z * B, dim=1, keepdim=True) 
    bw_violation_raw = total_bw - sce.max_bandwidth
    bw_violation = soft_relu(bw_violation_raw)          

    # =============== 5. delay violation =============
    delay_violation_raw = total_delay - sce.D_max
    delay_violation = soft_relu(delay_violation_raw)

    # =============== 6. penalty loss =================
    penalty_loss = (
        torch.mean(lambda_1 * bw_violation)+
        + torch.mean(rou1 / 2 * bw_violation ** 2)+
        + torch.mean(delay_violation)       
    )
    return total_delay, total_delay + penalty_loss, comp_delay_g, comp_delay_l

def train_deep_unfolded_pdd(round_num, fed_system, paras, sce, fmax, R_ac, epochs):
    comp_delay_g_all = []
    comp_delay_l_all = []

    model = DeepUnfoldedPDDMeta(
        sce, paras, fmax, global_loss_norm, local_loss_norm, num_layers=paras.iterations,
        B_max=sce.max_bandwidth, hidden_dim=32
    ).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=paras.lr, betas=(0.9, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=paras.epochs, eta_min=1e-6)

    for epoch in range(epochs):
        system_state = generate_channel_gains(round_num, paras.batch_size, sce.clients, sce.max_distance)

        optimizer.zero_grad()

        all_solutions = model(system_state)
        final_solution = all_solutions[-1]
    
        total_delay, loss, comp_delay_g, comp_delay_l = unsupervised_loss(system_state, final_solution, sce, paras, fmax, R_ac)

        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 1 == 0:
            print(f'Epoch {epoch}, Loss: {total_delay.item():.4f}')

        E2E_delay.append(total_delay.item())
        comp_delay_g_all.append(comp_delay_g[1])
        comp_delay_l_all.append(comp_delay_l[1])
        numbers.append(epoch)

    z, B, f_p, f_g, lambda_1, rou1 = final_solution
    acc_global, loss_global, acc_local, loss_local = fed_system.Fed_training(z[0])


    return numbers, E2E_delay, acc_global, loss_global, acc_local, loss_local, comp_delay_g_all, comp_delay_l_all


def uniform_repeat(min_val, max_val, num_clients):
    values = np.arange(min_val, max_val + 1)
    repeat_times = int(np.ceil(num_clients / len(values)))
    
    expanded = np.tile(values, repeat_times)
    np.random.shuffle(expanded)
    
    return expanded[:num_clients]


if __name__ == '__main__':
    nums = []
    accuracy_global = []
    accuracy_pfl = []
    coverage_stats = []
    loss_train_pfl = []
    loss_test_pfl = []
    accuracy_train_pfl = []
    accuracy_test_pfl = []
    loss_globals = []
    E2E_delay_global = []
    comp_de_g_all = []
    comp_de_l_all = []
    accuraciess = []
    lossess = []
    parser = argparse.ArgumentParser()
    parser.add_argument('-c1', '--config_path1', type=str, default='deep_unfolding/Config/config_1.json')
    parser.add_argument('-c2', '--config_path2', type=str, default='deep_unfolding/Config/config_2.json')
    parser.add_argument('-n', '--ntrials', type=int, default=1)
    args = parser.parse_args()

    # 加载配置文件
    sce = DotDic(json.loads(open(args.config_path1, 'r').read()))
    paras = DotDic(json.loads(open(args.config_path2, 'r').read()))

    def gen_fmax_uniform(U, mu, h):
        num_levels=5
        low  = mu * (1 - h)
        high = mu * (1 + h)
        levels = np.linspace(low, high, num_levels)
        per_level = int(np.ceil(U / num_levels))
        f = np.repeat(levels, per_level)
        f = f[:U]
        np.random.shuffle(f)
        return f
    
    U = sce.clients
    # mu = 4
    # h = 0.1
    # fmax = gen_fmax_uniform(
    #         U, mu, h)
    fmax = uniform_repeat(sce.f_min, sce.f_max, sce.clients) 
    # # ratios = 0.5
    # # f_p = fmax * ratios
    # # f_g = fmax - f_p
    R_ac = np.round(10 + (fmax - 1) * 1.5).astype(int)

    # 运行实验
    trial_paras = copy.deepcopy(paras)
    trial_sce = copy.deepcopy(sce)
    global_loss_norm = [0.0]
    local_loss_norm = torch.zeros(sce.clients, device=device, dtype=torch.float32)
    fed_system = FedLoRATrainingSystem(device=device, client_resources=fmax, global_epochs = paras.N, local_epochs = paras.M)
    fed_system.setup()
    trained_model = None
    delta1 = 0.02
    delta2 = 0.05
    stable_cnt = 0
    patience = 10
    for round_num in range(com_round):
        print(f"\n=== Round {round_num} ===")
        # epochs = paras.epochs
        if round_num ==0:
            epochs = paras.epochs
        else:
            epochs = 30
        numbers, E2E_delay, acc_global, loss_global, acc_local, loss_local, trained_model, comp_delay_g_all, comp_delay_l_all = train_deep_unfolded_pdd(round_num, fed_system, trial_paras, trial_sce, fmax, R_ac, epochs, prev_model=trained_model)
        # df1 = DataFrame({'numbe_1r': numbers, 'value': E2E_delay})
        # df1.to_excel('PDD_unfolding_delay_meta.xlsx',  index=False)

        nums.append(round_num)
        # if round_num ==0:
        #     delay = E2E_delay[199]
        # else:
        #     delay = E2E_delay[9]
        delay = E2E_delay[-1]
        E2E_delay_global.append(delay)
        accuracy_global.append(acc_global)
        loss_globals.append(loss_global)
        # accuracy_train_pfl.append(acc_local1)
        accuracy_test_pfl.append(acc_local)
        # loss_train_pfl.append(loss_local1)
        loss_test_pfl.append(loss_local)
        comp_de_g_all.append(comp_delay_g_all[-1])
        comp_de_l_all.append(comp_delay_l_all[-1])
        # accuraciess.append(accuracies)
        # lossess.append(losses)
        if round_num > 10:
            cond1 = abs(loss_globals[-1] - loss_globals[-2]) <= delta1
            cond2 = abs(loss_test_pfl[-1] - loss_test_pfl[-2]) <= delta2

            if cond1 and cond2:
                stable_cnt += 1
            else:
                stable_cnt = 0

            if stable_cnt >= patience:
                print(f"Early stopping triggered at round {round_num}.")
                break



        # if global_loss_norm < 1e-4 and round_num>10:
        #     print(f"Early stopping triggered at round {round_num}.")
        #     break
        # if round_num ==0:
        #     df1 = DataFrame({'numbe_1r': numbers, 'value': E2E_delay})
        #     df1.to_excel('PDD_unfolding_delay_meta1.xlsx',  index=False)
            
        #     plt.figure()
        #     plt.plot(numbers, E2E_delay, color='red', label='loss')
        #     plt.legend()
        #     plt.savefig('loss_meta.png', dpi=300)
        #     plt.show()
        #     plt.close()
    df1 = DataFrame({'number': nums, 'value1': E2E_delay_global, 'value2': comp_de_g_all, 'value3': comp_de_l_all})
    df1.to_excel('deep_unfolding/excels/meta_delay_0519_r5_1.xlsx',  index=False)

    # plt.figure()
    # plt.plot(nums, accuracy_global, color='red', label='global_acc_2_3')
    # plt.legend()
    # plt.savefig('global_acc2_3.png', dpi=300)
    # # plt.show()  
    # # plt.close()  

    # plt.figure()
    # plt.plot(nums, loss_globals, color='red', label='global_loss_2_3')
    # plt.legend()
    # plt.savefig('global_loss2_3.png', dpi=300)

    # # 第二张图：local_acc
    # plt.figure()
    # plt.plot(nums, accuracy_test_pfl, color='blue', label='local_acc_2_3')
    # plt.legend()
    # plt.savefig('local_acc2_3.png', dpi=300)

    # plt.figure()
    # plt.plot(nums, loss_test_pfl, color='red', label='glocal_loss_2_3')
    # plt.legend()
    # plt.savefig('local_loss2_3.png', dpi=300)

    df1 = DataFrame({'number': nums, 'value1': accuracy_global, 'value2': loss_globals, 'value3': accuracy_test_pfl, 'value4': loss_test_pfl})
    df1.to_excel('deep_unfolding/excels/acc_loss_0519_r5_1.xlsx',  index=False)
        


    
