import math
import re
import statistics

def metric(sample, label, global_mean=None):
    """
    方案2专用metric函数：完全对齐grpo_reward.py的核心逻辑（样本级整体计算）
    :param sample: 单个样本的预测值（展平后一维列表）→ 对应仓库的num_predit
    :param label: 单个样本的真实值（展平后一维列表）→ 对应仓库的num_real
    :param global_mean: 全局均值（优先传入，无则用label有效值计算）→ 对应仓库extract_mean_ptp的mean
    :return: mae, rmse, nrmse（均为float，对齐仓库mae_monitor/nrmse逻辑）
    """
    # ========== 步骤1：对齐仓库的长度截断逻辑（grpo_reward.py line62-68） ==========
    if len(sample) != len(label):
        # 预测长则截断预测，真实值长则截断真实值（仓库逻辑）
        if len(sample) > len(label):
            sample = sample[:len(label)]
        else:
            label = label[:len(sample)]
    
    # ========== 步骤2：对齐仓库的None值过滤逻辑（grpo_reward.py nrmse函数 line40） ==========
    n_pairs = [(p, t) for p, t in zip(sample, label) if p is not None and t is not None]
    n = len(n_pairs)
    if n == 0:
        return 0.0, 0.0, 0.0  # 无有效对返回0（仓库返回None，适配计算均值）
    
    # ========== 步骤3：对齐mae_monitor逻辑（grpo_reward.py line198） ==========
    mae = sum(abs(p - t) for p, t in n_pairs) / n
    
    # ========== 步骤4：对齐nrmse函数的MSE/RMSE逻辑（grpo_reward.py line42） ==========
    mse = sum((p - t) ** 2 for p, t in n_pairs) / n
    rmse = math.sqrt(mse)
    
    # ========== 步骤5：对齐nrmse函数的全局均值逻辑（grpo_reward.py line44） ==========
    # 优先用传入的global_mean（对应仓库extract_mean_ptp的mean），无则用label有效值计算
    if global_mean is None:
        true_valid = [t for p, t in n_pairs]
        global_mean = sum(true_valid) / len(true_valid)
    
    eps = 1e-8
    if global_mean == 0:
        nrmse = 0.0  # 防除零（仓库返回None，适配后续计算）
    else:
        nrmse = rmse / abs(global_mean)  # 完全对齐仓库nrmse公式（line45）
    
    return mae, rmse, nrmse

# 辅助函数：将张量样本转为仓库格式的num_list（适配用户原有张量输入）
def tensor_to_num_list(tensor_sample):
    """
    将单个样本的张量（T, N）转为仓库格式的一维列表（模拟token_num_list的输出）
    :param tensor_sample: 单个样本的张量 → 形状(T, N)
    :return: 一维列表，包含数值/None（对齐仓库num_predit/num_real格式）
    """
    # 展平为一维，转为列表（用户场景无FP-NAN，故无None，仅数值）
    num_list = tensor_sample.flatten().cpu().numpy().tolist()
    # 若有需要模拟仓库的None值（比如缺失值），可在此处处理
    return num_list

# 辅助函数：提取global_mean（对齐仓库extract_mean_ptp，若用户无字符串标签则用真实值均值）
def get_global_mean(label_num_list):
    """
    对齐仓库extract_mean_ptp逻辑，若无字符串标签则用真实值有效均值
    :param label_num_list: 真实值的num_list（一维）
    :return: global_mean（float）
    """
    # 过滤None值
    valid_label = [t for t in label_num_list if t is not None]
    if not valid_label:
        return 0.0
    return sum(valid_label) / len(valid_label)