import torch
from torch import optim
import numpy as np
import argparse
import time
import os
import random
from torch.utils.data import DataLoader
from data_provider.data_loader_emb import Dataset_ST_Vision_LLM_for_few_shot, Dataset_ST_Vision_LLM, Dataset_MI_P2MFS, Dataset_Traffic_long, Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_MI_TN
from models.MFDPL_nodecoder import Dual
from utils.metrics import MSE, MAE, metric

from utils.metrics2 import metric as metric2
from utils.metrics2 import tensor_to_num_list, get_global_mean
import statistics

import faulthandler
faulthandler.enable()
torch.cuda.empty_cache()
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:150"

def calculate_mae_repo_style(yhat_inv, real_inv):
    """
    计算与 st-vision-llm 仓库逻辑一致的 MAE。
    """
    # 0. 转为 Numpy
    if torch.is_tensor(yhat_inv): yhat_inv = yhat_inv.cpu().detach().numpy()
    if torch.is_tensor(real_inv): real_inv = real_inv.cpu().detach().numpy()

    # ==========================================
    # 第一步：计算绝对误差 (Absolute Error)
    # ==========================================
    # shape: (B, T, N)
    abs_diff = np.abs(yhat_inv - real_inv)

    # ==========================================
    # 第二步：计算每个序列的 MAE
    # ==========================================
    # 对应仓库逻辑：对单个样本的时间序列求平均
    # axis=1 是时间维度 T
    # 结果 shape: (B, N) -> 代表每个基站序列的 MAE
    mae_matrix = np.mean(abs_diff, axis=1)

    # ==========================================
    # 第三步：计算全局平均 MAE
    # ==========================================
    # 对所有样本 (B) 和所有基站 (N) 的 MAE 值求平均
    final_mae = np.mean(mae_matrix)

    return final_mae

def calculate_rmse_repo_style(yhat_inv, real_inv):
    """
    计算与 st-vision-llm 仓库逻辑一致的 RMSE。
    
    逻辑：
    1. 把数据看作 B*N 个独立的序列，每个序列长度为 T。
    2. 对每个序列单独计算 RMSE。
    3. 对所有序列的 RMSE 求平均。
    """
    # 0. 转为 Numpy
    if torch.is_tensor(yhat_inv): yhat_inv = yhat_inv.cpu().detach().numpy()
    if torch.is_tensor(real_inv): real_inv = real_inv.cpu().detach().numpy()

    # ==========================================
    # 第一步：计算每个序列的 MSE
    # ==========================================
    # 输入 shape: (B, T, N)
    # 我们需要在时间维度 (axis=1, 即 T) 上计算均方误差
    # 结果 shape: (B, N) -> 代表 B 个时间窗口下，N 个基站各自的 MSE
    mse_matrix = np.mean((yhat_inv - real_inv) ** 2, axis=1)

    # ==========================================
    # 第二步：计算每个序列的 RMSE (先开根号)
    # ==========================================
    # 这一步是关键！我们在求全局平均之前，先对每个样本开了根号
    # 结果 shape: (B, N)
    rmse_matrix = np.sqrt(mse_matrix)

    # ==========================================
    # 第三步：计算全局平均 RMSE
    # ==========================================
    # 对所有样本 (B) 和所有基站 (N) 的 RMSE 值求平均
    final_rmse = np.mean(rmse_matrix)

    return final_rmse



def calculate_nrmse_repo_style(yhat_inv, real_inv):
    """
    输入:
        yhat_inv: (B, T, N) 
        real_inv: (B, T, N)
    输出:
        final_nrmse: float (与仓库逻辑一致)
    """
    # 0. 预处理：转为 Numpy
    if torch.is_tensor(yhat_inv): yhat_inv = yhat_inv.cpu().detach().numpy()
    if torch.is_tensor(real_inv): real_inv = real_inv.cpu().detach().numpy()

    # ==========================================
    # 第一步：计算 B 个 Global Mean (分母)
    # ==========================================
    # 逻辑：对于每一个 Batch (时间窗口)，计算该窗口内所有时间步(T)和所有基站(N)的均值
    # shape: (B, T, N) -> mean over (1, 2) -> (B,)
    batch_global_means = np.mean(real_inv, axis=(1, 2))
    
    # 安全处理：取绝对值，防除零
    batch_global_means = np.abs(batch_global_means)
    batch_global_means[batch_global_means < 1e-8] = 1e-8

    # ==========================================
    # 第二步：计算 B*N 个序列的 RMSE (分子)
    # ==========================================
    # 为了方便计算，建议先把 T (时间) 放到最后，或者指定 axis
    # 这里我们保持 (B, T, N)，直接对 axis=1 (Time) 算 RMSE
    
    # 1. 计算 MSE (每个基站单独算) -> 结果 shape (B, N)
    mse_matrix = np.mean((yhat_inv - real_inv) ** 2, axis=1)
    
    # 2. 开根号得到 RMSE -> 结果 shape (B, N)
    rmse_matrix = np.sqrt(mse_matrix)

    # ==========================================
    # 第三步：按 Batch 对应归一化
    # ==========================================
    # 关键点：rmse_matrix 是 (B, N)，batch_global_means 是 (B,)
    # 我们需要让第 b 行的所有 N 个基站，都除以 batch_global_means[b]
    
    #利用广播机制：(B, N) / (B, 1)
    nrmse_matrix = rmse_matrix / batch_global_means[:, None]

    # ==========================================
    # 第四步：计算最终平均值
    # ==========================================
    # 仓库逻辑是 sum(all_rewards) / count，即求整体平均
    final_nrmse = np.mean(nrmse_matrix)
    
    return final_nrmse

# # 定义一个检查函数，判断张量是否包含NaN或Inf
# def check_missing_values(tensor, tensor_name):
#     print("1")
#     has_nan = torch.isnan(tensor).any().item()  # 检查是否有NaN
#     has_inf = torch.isinf(tensor).any().item()  # 检查是否有Inf
#     if has_nan or has_inf:
#         print(f"张量 {tensor_name} 存在缺失值：")
#         if has_nan:
#             print(f"  - 包含 {torch.isnan(tensor).sum().item()} 个 NaN")
#         if has_inf:
#             print(f"  - 包含 {torch.isinf(tensor).sum().item()} 个 Inf")
#     else:
#         print(f"张量 {tensor_name} 无缺失值")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--is_training", type=int, default=1, help="is_training")
    parser.add_argument("--device", type=str, default="cuda", help="")
    parser.add_argument("--root_path", type=str, default="", help="data path")
    parser.add_argument("--data_path", type=str, default="ETTm1", help="data path")
    parser.add_argument("--channel", type=int, default=32, help="number of features")
    parser.add_argument("--num_nodes", type=int, default=7, help="number of nodes")
    parser.add_argument("--seq_len", type=int, default=96, help="seq_len")
    parser.add_argument("--pred_len", type=int, default=96, help="out_len")
    parser.add_argument("--batch_size", type=int, default=128, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--dropout_n", type=float, default=0.2, help="dropout rate of neural network layers")
    parser.add_argument("--d_llm", type=int, default=768, help="hidden dimensions")
    parser.add_argument("--e_layer", type=int, default=1, help="layers of transformer encoder")
    parser.add_argument("--d_layer", type=int, default=1, help="layers of transformer decoder")
    parser.add_argument("--head", type=int, default=8, help="heads of attention")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="weight decay rate")
    parser.add_argument("--num_workers", type=int, default=10)
    parser.add_argument("--model_name", type=str, default="gpt2", help="llm")
    parser.add_argument("--epochs", type=int, default=100, help="")
    parser.add_argument('--seed', type=int, default=2024, help='random seed')
    parser.add_argument('--d_ff', type=int, default=2024, help='number of features')
    parser.add_argument('--convloss', type=float, default=0.1, help='number of features')
    parser.add_argument('--target', type=str, default="5354", help='target')
    # 新增训练集的比例 用于小样本和零样本实验
    parser.add_argument("--train_percent", type=float, default=100, help="weight decay rate")
    parser.add_argument(
        "--es_patience",
        type=int,
        default=10,
        help="quit if no improvement after this many iterations",
    )
    parser.add_argument(
        "--save",
        type=str,
        default="./checkpoints/",
        help="save path",
    )
    return parser.parse_args()

class trainer:
    def __init__(
        self,
        scaler,
        channel,
        num_nodes,
        seq_len,
        pred_len,
        dropout_n,
        d_llm,
        e_layer,
        d_layer,
        head,
        lrate,
        wdecay,
        device,
        epochs,
        d_ff
    ):
        self.model = Dual(
            device=device, channel=channel, num_nodes=num_nodes, seq_len=seq_len, pred_len=pred_len, 
            dropout_n=dropout_n, d_llm=d_llm, e_layer=e_layer, d_layer=d_layer, head=head, energy_ratio=0.8, num_experts=4, top_k=3,d_ff=d_ff
        )
        
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=min(epochs, 50), eta_min=1e-6)
        self.loss = MSE
        self.MAE = MAE
        self.clip = 5
        print("The number of trainable parameters: {}".format(self.model.count_trainable_params()))
        print("The number of parameters: {}".format(self.model.param_num()))
        # print(self.model)

    def train(self, input, mark, embeddings, real):
        self.model.train()
        self.optimizer.zero_grad()
        predict, balance_loss = self.model(input, mark, embeddings)
        loss = 0.9*self.loss(predict, real) + 0.1*balance_loss
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = self.MAE(predict, real)
        return loss.item(), mae.item()
    
    def eval(self, input, mark, embeddings, real_val):
        self.model.eval()
        with torch.no_grad():
            predict, balance_loss = self.model(input, mark, embeddings)
        loss = 0.9*self.loss(predict, real_val) + 0.1*balance_loss
        mae = self.MAE(predict, real_val)
        return loss.item(), mae.item()

def load_data(args):
    data_map = {
        'ETTh1': Dataset_ETT_hour,
        'ETTh2': Dataset_ETT_hour,
        'ETTm1': Dataset_ETT_minute,
        'ETTm2': Dataset_ETT_minute,
        'Milan_internet': Dataset_MI_TN,
        'TrafficNC_long': Dataset_Traffic_long,
        'TrafficNC_long_user_poi': Dataset_Traffic_long,
        'milan': Dataset_MI_P2MFS,
        'milan_internet_ST':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_12_10': Dataset_ST_Vision_LLM,
        'milan_internet_ST_12_30': Dataset_ST_Vision_LLM,
        'milan_internet_ST_12_60': Dataset_ST_Vision_LLM,
        'milan_internet_ST_12_36': Dataset_ST_Vision_LLM,
        'milan_sms_ST_12_36': Dataset_ST_Vision_LLM,
        'trentino_internet_ST_12_36': Dataset_ST_Vision_LLM,
        'trentino_sms_ST_12_36': Dataset_ST_Vision_LLM,
        # baseline C部分fewshot实验 即使用前5%或10%的数据训练
        'trentino_internet_ST_12_36_few_shot10':Dataset_ST_Vision_LLM_for_few_shot,
        'trentino_sms_ST_12_36_few_shot10':Dataset_ST_Vision_LLM_for_few_shot,
        'milan_internet_ST_12_36_few_shot10':Dataset_ST_Vision_LLM_for_few_shot,
        'milan_sms_ST_12_36_few_shot10':Dataset_ST_Vision_LLM_for_few_shot,
        'trentino_internet_ST_12_36_few_shot5':Dataset_ST_Vision_LLM_for_few_shot,
        'trentino_sms_ST_12_36_few_shot5':Dataset_ST_Vision_LLM_for_few_shot,
        'milan_internet_ST_12_36_few_shot5':Dataset_ST_Vision_LLM_for_few_shot,
        'milan_sms_ST_12_36_few_shot5':Dataset_ST_Vision_LLM_for_few_shot,

        # 消融实验
        'milan_internet_ST_wo_ts_statics_12_1':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_ts_statics_12_10':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_ts_statics_12_30':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_ts_statics_12_60':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_ts_statics_12_36':Dataset_ST_Vision_LLM, 
        'milan_sms_ST_wo_ts_statics_12_36':Dataset_ST_Vision_LLM, 
        'trentino_internet_ST_wo_ts_statics_12_36':Dataset_ST_Vision_LLM, 
        'trentino_sms_ST_wo_ts_statics_12_36':Dataset_ST_Vision_LLM,

        'milan_internet_ST_wo_ts_12_1':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_ts_12_10':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_ts_12_30':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_ts_12_60':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_ts_12_36':Dataset_ST_Vision_LLM, 
        'milan_sms_ST_wo_ts_12_36':Dataset_ST_Vision_LLM, 
        'trentino_internet_ST_wo_ts_12_36':Dataset_ST_Vision_LLM, 
        'trentino_sms_ST_wo_ts_12_36':Dataset_ST_Vision_LLM,

        'milan_internet_ST_wo_fs_12_1':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_fs_12_10':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_fs_12_30':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_fs_12_60':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_fs_12_36':Dataset_ST_Vision_LLM, 
        'milan_sms_ST_wo_fs_12_36':Dataset_ST_Vision_LLM, 
        'trentino_internet_ST_wo_fs_12_36':Dataset_ST_Vision_LLM, 
        'trentino_sms_ST_wo_fs_12_36':Dataset_ST_Vision_LLM,

        'milan_internet_ST_wo_vs_12_1':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_vs_12_10':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_vs_12_30':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_vs_12_60':Dataset_ST_Vision_LLM, 
        'milan_internet_ST_wo_vs_12_36':Dataset_ST_Vision_LLM, 
        'milan_sms_ST_wo_vs_12_36':Dataset_ST_Vision_LLM, 
        'trentino_internet_ST_wo_vs_12_36':Dataset_ST_Vision_LLM, 
        'trentino_sms_ST_wo_vs_12_36':Dataset_ST_Vision_LLM,

    }
    data_class = data_map.get(args.data_path, Dataset_Custom)
    train_set = data_class(flag='train', scale=True, size=[args.seq_len, 0, args.pred_len], data_path=args.data_path, target = args.target, root_path = args.root_path, percent=args.train_percent)
    val_set = data_class(flag='val', scale=True, size=[args.seq_len, 0, args.pred_len], data_path=args.data_path,target = args.target, root_path = args.root_path, percent=args.train_percent)
    test_set = data_class(flag='test', scale=True, size=[args.seq_len, 0, args.pred_len], data_path=args.data_path, target = args.target, root_path = args.root_path, percent=args.train_percent)

    scaler = train_set.scaler

    # 新增：打印数据集长度，对比实际h5文件数量
    # print(f"train_set __len__ 返回值: {len(train_set)}")  # 关键：看是否大于6889

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, drop_last=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)

    # return train_loader, val_loader, test_loader, scaler
    return train_set, val_set, test_set, train_loader, val_loader, test_loader, scaler

def seed_it(seed):
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.enabled = True
    torch.manual_seed(seed)

def main():
    args = parse_args()
    train_set, val_set, test_set, train_loader, val_loader, test_loader,scaler = load_data(args)

    print()
    seed_it(args.seed)
    # device = torch.device(args.device)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    loss = 9999999
    test_log = 999999
    epochs_since_best_mse = 0

    path = os.path.join(args.save,
                        f"{args.data_path}_noEnDn_{args.seq_len}_{args.pred_len}_lr{args.learning_rate}_c{args.channel}_df{args.d_ff}_el{args.e_layer}_dl{args.d_layer}_dn{args.dropout_n}_bs{args.batch_size}_seed{args.seed}/")
    if not os.path.exists(path):
        os.makedirs(path)
     
    his_loss = []
    val_time = []
    train_time = []
    print(args)

    engine = trainer(
        scaler=scaler,
        channel=args.channel,
        num_nodes=args.num_nodes,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        dropout_n=args.dropout_n,
        d_llm=args.d_llm,
        e_layer=args.e_layer,
        d_layer=args.d_layer,
        head=args.head,
        lrate=args.learning_rate,
        wdecay=args.weight_decay,
        device=device,
        epochs=args.epochs,
        d_ff = args.d_ff
    )

    print("Start training...", flush=True)
    if args.is_training == 1:
        # 【修改点 1】初始化比较变量为无穷大
        loss = np.inf      # 确保第一个 epoch 的 loss 一定比这个小
        test_log = np.inf  # 确保第一个 epoch 的 test mse 一定比这个小
        # 【修改点 2】给 bestid 一个默认初始值
        bestid = 1         # 默认为第1个epoch，防止从未更新导致报错

        for i in range(1, args.epochs + 1):
            t1 = time.time()
            train_loss = []
            train_mae = []
            
            for iter, (x,y,x_mark,y_mark, embeddings) in enumerate(train_loader):
                trainx = torch.Tensor(x).to(device) # [B, L, N]
                trainy = torch.Tensor(y).to(device)
                trainx_mark = torch.Tensor(x_mark).to(device) 
                train_embedding = torch.Tensor(embeddings).to(device)
                metrics = engine.train(trainx, trainx_mark, train_embedding, trainy)
                train_loss.append(metrics[0])
                train_mae.append(metrics[1])

            t2 = time.time()
            log = "Epoch: {:03d}, Training Time: {:.4f} secs"
            print(log.format(i, (t2 - t1)))
            train_time.append(t2 - t1)

            # validation
            val_loss = []
            val_mae = []
            s1 = time.time()

            # # 输出val_loader的长度（即验证集的批次数量）
            # print(f"val_loader的批次数量：{len(val_loader)}")

            for iter, (x,y,x_mark,y_mark, embeddings) in enumerate(val_loader):
                valx = torch.Tensor(x).to(device)
                valy = torch.Tensor(y).to(device)
                valx_mark = torch.Tensor(x_mark).to(device)
                val_embedding = torch.Tensor(embeddings).to(device)

                # # 逐个检查四个张量
                # check_missing_values(valx, "valx")
                # check_missing_values(valy, "valy")
                # check_missing_values(valx_mark, "valx_mark")
                # check_missing_values(val_embedding, "val_embedding")

                metrics = engine.eval(valx, valx_mark, val_embedding, valy)
                val_loss.append(metrics[0])
                val_mae.append(metrics[1])

            s2 = time.time()
            log = "Epoch: {:03d}, Validation Time: {:.4f} secs"
            print(log.format(i, (s2 - s1)))
            val_time.append(s2 - s1)

            mtrain_loss = np.mean(train_loss)
            mtrain_mae = np.mean(train_mae)
            mvalid_loss = np.mean(val_loss)
            mvalid_mae = np.mean(val_mae)

            his_loss.append(mvalid_loss)
            print("-----------------------")

            log = "Epoch: {:03d}, Train Loss: {:.4f}, Train MAE: {:.4f} "
            print(
                log.format(i, mtrain_loss, mtrain_mae),
                flush=True,
            )
            log = "Epoch: {:03d}, Valid Loss: {:.4f}, Valid MAE: {:.4f}"
            print(
                log.format(i, mvalid_loss, mvalid_mae),
                flush=True,
            )

            if mvalid_loss < loss:
                print("###Update tasks appear###")
                if i <= 10:
                    # It is not necessary to print the results of the testset when epoch is less than n, because the model has not yet converged.
                    loss = mvalid_loss
                    torch.save(engine.model.state_dict(), path + "best_model.pth")
                    bestid = i
                    epochs_since_best_mse = 0
                    print("Updating! Valid Loss:{:.4f}".format(mvalid_loss), end=", ")
                    print("epoch: ", i)
                else:
                    test_outputs = []
                    test_y = []

                    for iter, (x,y,x_mark,y_mark, embeddings) in enumerate(test_loader):
                        testx = torch.Tensor(x).to(device)
                        testy = torch.Tensor(y).to(device)
                        testx_mark = torch.Tensor(x_mark).to(device)
                        test_embedding = torch.Tensor(embeddings).to(device)
                        with torch.no_grad():
                            preds, balance_loss = engine.model(testx, testx_mark, test_embedding)
                        test_outputs.append(preds)
                        test_y.append(testy)
                    
                    test_pre = torch.cat(test_outputs, dim=0)
                    test_real = torch.cat(test_y, dim=0)

                    amse = []
                    amae = []
                    
                    for j in range(args.pred_len):
                        pred = test_pre[:, j,].to(device)
                        real = test_real[:, j, ].to(device)
                        metrics = metric(pred, real)
                        log = "Evaluate best model on test data for horizon {:d}, Test MSE: {:.4f}, Test MAE: {:.4f}"
                        amse.append(metrics[0])
                        amae.append(metrics[1])

                    log = "On average horizons, Test MSE: {:.4f}, Test MAE: {:.4f}"
                    print(
                        log.format(
                            np.mean(amse), np.mean(amae)
                        )
                    )

                    if np.mean(amse) < test_log:
                        test_log = np.mean(amse)
                        loss = mvalid_loss
                        torch.save(engine.model.state_dict(), path + "best_model.pth")
                        epochs_since_best_mse = 0
                        print("Test low! Updating! Test Loss: {:.4f}".format(np.mean(amse)), end=", ")
                        print("Test low! Updating! Valid Loss: {:.4f}".format(mvalid_loss), end=", ")

                        bestid = i
                        print("epoch: ", i)
                    else:
                        epochs_since_best_mse += 1
                        print("No update")

            else:
                epochs_since_best_mse += 1
                print("No update")

            engine.scheduler.step()

            if epochs_since_best_mse >= args.es_patience and i >= args.epochs//2: # early stop
                break

        # Output consumption
        print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
        print("Average Validation Time: {:.4f} secs".format(np.mean(val_time)))

        # Test
        print("Training ends")
        print("The epoch of the best result：", bestid)
        print("The valid loss of the best model", str(round(his_loss[bestid - 1], 4)))
   
    engine.model.load_state_dict(torch.load(path + "best_model.pth"))
    
    test_outputs = []
    test_y = []

    outputs = []
    engine.model.eval()
    for iter, (x,y,x_mark,y_mark, embeddings) in enumerate(test_loader):
        testx = torch.Tensor(x).to(device)
        testy = torch.Tensor(y).to(device)
        testx_mark = torch.Tensor(x_mark).to(device)
        test_embedding = torch.Tensor(embeddings).to(device)
        with torch.no_grad():
            preds, balance_loss = engine.model(testx, testx_mark, test_embedding)

        # preds = preds.detach().cpu().numpy()
        # testy = testy.detach().cpu().numpy()
        # shape = preds.shape
        # for sample in preds_cpu:  # 遍历64个样本，每个样本是(100,)
        #     preds_inv.append(test_set.inverse_transform(sample))
        # print(preds.shape)
        # preds = test_set.inverse_transform(preds).reshape(shape)
        # testy = test_set.inverse_transform(testy).reshape(shape)

        # test_outputs.append(preds)
        test_y.append(testy)

        outputs.append(preds)

    # preds = np.array(test_outputs)
    # trues = np.array(test_y)
    yhat = torch.cat(outputs, dim=0)
    print(yhat.shape)
    test_y = torch.cat(test_y, dim=0)
    print(test_y.shape)
    # test_pre = torch.cat(test_outputs, dim=0)
    # test_real = torch.cat(test_y, dim=0)

    # mae, rmse, nrmse = metric(preds, trues)

    # 2. 【关键步骤】整体反归一化
    # 假设 scaler 是 sklearn 的 StandardScaler
    # 需要 reshape 成 (Batch * Time, Nodes) 以匹配 (N_samples, N_features)
    B, T, N = yhat.shape
    
    # 整体反归一化预测值
    yhat_inv = scaler.inverse_transform(yhat.reshape(-1, N)).reshape(B, T, N)
    
    # 整体反归一化真实值
    real_inv = scaler.inverse_transform(test_y.reshape(-1, N)).reshape(B, T, N)
    print("整体均值"+ str(torch.mean(real_inv).item()))
    amae = []
    armse = []
    anrmse = []

    st_amae = []
    st_armse = []
    st_anrmse = []
    
    for j in range(args.pred_len):
        pred = yhat_inv[:, j,].to(device)
        real = real_inv[:, j, ].to(device)
        # pred = scaler.inverse_transform(yhat[:, j, :])
        # real = scaler.inverse_transform(test_y[:, j, :])
        # print("pred")
        # print(pred)
        # print("real")
        # print(real)
        metrics = metric(pred, real)
        log = "Evaluate best model on test data for horizon {:d}, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test NRMSE: {:.4f}"
        
        amae.append(metrics[0])
        armse.append(metrics[1])
        anrmse.append(metrics[2])
    
    for j in range(yhat.shape[2]):
        # 直接切片
        pred = yhat_inv[:, :, j] # Shape: (Batch, Time)
        real = real_inv[:, :, j]
        
        # print("pred")
        # print(pred)
        # print("real")
        # print(real)
        metrics = metric(pred, real)
        log = "ST_Vision_LLM Evaluate best model on test data for horizon {:d}, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test NRMSE: {:.4f}"
        
        st_amae.append(metrics[0])
        st_armse.append(metrics[1])
        st_anrmse.append(metrics[2])

    log = "On average horizons, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test NRMSE: {:.4f}"
    print(log.format(np.mean(amae), np.mean(armse), np.mean(anrmse)))

    ST_log = "ST_Vision_LLM: On average horizons, Test MAE: {:.4f}, Test RMSE: {:.4f}, Test NRMSE: {:.4f}"
    print(ST_log.format(np.mean(st_amae), np.mean(st_armse), np.mean(st_anrmse)))

    # 调用
    mae_val = calculate_mae_repo_style(yhat_inv, real_inv)
    print(f"Repo Style MAE: {mae_val:.4f}")

    # 调用
    rmse_val = calculate_rmse_repo_style(yhat_inv, real_inv)
    print(f"Repo Style RMSE: {rmse_val:.4f}")

    # 调用
    nrmse_value = calculate_nrmse_repo_style(yhat_inv, real_inv)
    print(f"Repo Style NRMSE: {nrmse_value:.4f}")

    

if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print("Total time spent: {:.4f}".format(t2 - t1))