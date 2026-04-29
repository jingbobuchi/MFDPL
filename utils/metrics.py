import numpy as np
import math
import torch
import torch.nn as nn

def RSE(pred, true):
    return np.sqrt(np.sum((true-pred)**2)) / np.sqrt(np.sum((true-true.mean())**2))

def CORR(pred, true):
    u = ((true-true.mean(0))*(pred-pred.mean(0))).sum(0) 
    d = np.sqrt(((true-true.mean(0))**2*(pred-pred.mean(0))**2).sum(0))
    return (u/d).mean(-1)

def MAE(pred, true):
    return torch.mean(torch.abs(pred - true))

def MSE(pred, true):
    return torch.mean((pred - true) ** 2)

def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))

def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))

def metric(pred, true):
    # 确保pred和true是torch张量（防止输入为numpy数组）
    if not torch.is_tensor(pred):
        pred = torch.tensor(pred, dtype=torch.float32)
    if not torch.is_tensor(true):
        true = torch.tensor(true, dtype=torch.float32)
    
    mse = MSE(pred, true).item()
    mae = MAE(pred, true).item()
    # rmse = RMSE(pred, true)
    # mape = MAPE(pred, true)
    # mspe = MSPE(pred, true)
    
    # return mae,mse,rmse,mape,mspe

    
    
    
    # 计算MSE、MAE、RMSE
    mse = nn.functional.mse_loss(pred, true).item()
    mae = nn.functional.l1_loss(pred, true).item()
    rmse = math.sqrt(mse)  # 或用torch.sqrt(torch.tensor(mse)).item()
    
    # 计算归一化因子（处理除以零的情况，添加eps）
    eps = 1e-8
    # 1. 真实值的范围（max-min）
    # true_range = torch.max(true) - torch.min(true)
    # 2. 真实值的均值（取绝对值避免负号）
    # true_mean = torch.abs(torch.mean(true))
    true_mean = torch.mean(true)
    # print(true)
    # 3. 真实值的标准差
    # true_std = torch.std(true)
    
    # 计算不同归一化方式的NRMSE
    # 按范围归一化（最常用）
    # nrmse_range = rmse / (true_range + eps)
    # 按均值归一化
    # nrmse_mean = rmse / (true_mean + eps)
    nrmse_mean = rmse / true_mean
    # 按标准差归一化
    # nrmse_std = rmse / (true_std + eps)
    
    # 可选：返回多种NRMSE，或只返回最常用的nrmse_range
    return mae, rmse, nrmse_mean.item()
    # return mse,mae