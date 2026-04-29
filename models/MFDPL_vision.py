import torch.nn as nn
from einops import rearrange
from layers.StandardNorm import Normalize
from layers.Cross_Modal_Align import CrossModal
import torch
import torch.nn.functional as F


# ======================
# FFT 能量阈值分解器 (向量化)
# ======================
class FrequencyDecomposer(nn.Module):
    """
    动态按累计能量阈值 (energy_ratio) 保留主要频率成分
    向量化 GPU 并行实现
    """
    def __init__(self, energy_ratio=0.9):
        super().__init__()
        self.energy_ratio = energy_ratio

    def batch_fft_energy(self, x):
        """
        Args:
            x: [B, T, D] 实值时序数据
        Returns:
            time_main: [B, T, D] 主要频率分量的时域信号
            time_residual: [B, T, D] 残差信号
        """
        B, T, D = x.shape
        # FFT -> [B, T, D], 复数
        x_freq = torch.fft.fft(x, dim=1)
        power = torch.abs(x_freq) ** 2   # 能量谱 [B, T, D]

        # (1) 排序能量
        sorted_vals, sorted_idx = torch.sort(power, dim=1, descending=True)   # [B, T, D]
        total_energy = power.sum(dim=1, keepdim=True)                         # [B, 1, D]

        # (2) 累积能量比例
        cum_energy = torch.cumsum(sorted_vals, dim=1) / (total_energy + 1e-8)  # [B, T, D]

        # (3) 找到 cutoff
        cutoff_mask = cum_energy < self.energy_ratio
        keep_num = cutoff_mask.sum(dim=1) + 1    # [B, D] 每个序列/维度要保留的频率个数

        # (4) 构造 mask (向量化 scatter)
        mask = torch.zeros_like(power, dtype=torch.bool)  # [B, T, D]
        arange_idx = torch.arange(T, device=x.device).view(1, T, 1).expand(B, T, D)  # [B, T, D]
        keep_num_exp = keep_num.unsqueeze(1)  # [B, 1, D]
        mask.scatter_(1, sorted_idx, arange_idx < keep_num_exp)

        # (5) 稀疏化频谱
        x_freq_main = x_freq * mask

        # (6) 逆 FFT
        time_main = torch.fft.ifft(x_freq_main, dim=1).real
        time_residual = x - time_main
        return time_main, time_residual


# ======================
# 稀疏门控专家融合
# ======================
class SparseMoE(nn.Module):
    def __init__(self, input_dim, num_experts=4, top_k=2, device="cuda:0"):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gating = nn.Linear(input_dim, num_experts).to(device)

    def forward(self, expert_inputs):
        adjusted = [exp.permute(0, 2, 1) for exp in expert_inputs]   # [B,N,C]
        combined = torch.stack(adjusted, dim=1)  # [B,E,N,C]
        B, E, N, C = combined.shape

        # --------------------------
        # 计算门控输入：对 N 取平均，保留 C 特征
        # [B,E,N,C] → mean over N → [B,E,C]
        # --------------------------
        expert_feat = combined.mean(dim=2)  # [B,E,C]

        # 展平 E 维度，送进 gating
        gate_input = expert_feat.reshape(B * E, C)   # [B*E, C]
        gate_logits = self.gating(gate_input)        # [B*E, E]

        # 每个专家只取对应的分数
        gate_logits = gate_logits.view(B, E, E)      # [B,E,E]
        gate_scores = gate_logits[:, torch.arange(E), torch.arange(E)]  # [B,E]
        gate_scores = F.softmax(gate_scores, dim=-1)  # [B,E]

        # --------------------------
        # Top-k 稀疏化
        # --------------------------
        topk_val, topk_idx = torch.topk(gate_scores, self.top_k, dim=-1)
        mask = torch.zeros_like(gate_scores).scatter_(1, topk_idx, 1.0)
        sparse_scores = gate_scores * mask
        sparse_scores = sparse_scores / (sparse_scores.sum(dim=-1, keepdim=True) + 1e-9)  # [B,E]

        # --------------------------
        # 专家加权融合
        # --------------------------
        sparse_scores = sparse_scores.view(B, E, 1, 1)  # [B,E,1,1]
        out = (combined * sparse_scores).sum(dim=1)     # [B,N,C]
        out = out.permute(0, 2, 1)  # [B,C,N]

        # 负载均衡 loss
        load = gate_scores.mean(dim=0)  # [E]
        balance_loss = -(load * torch.log(load + 1e-9)).sum()

        return out, balance_loss

'''
class SparseMoE(nn.Module):
    def __init__(self, input_dim, num_experts=3, top_k=3, device="cuda:0"):
        super().__init__()
        self.num_experts = num_experts  # E=3
        self.top_k = top_k
        # 门控层：输入维度=input_dim（64），输出维度=num_experts（3）
        self.gating = nn.Linear(input_dim, num_experts).to(device)

    def forward(self, expert_inputs):
        # --------------------------
        # 1. 修正专家输入维度顺序：[B, C, N] → [B, N, C]
        # --------------------------
        # 原始专家输入：[32,64,21] → 调整为 [32,21,64]（N在前，C在后）
        adjusted_experts = [expert.permute(0, 2, 1) for expert in expert_inputs]
        # 堆叠3个专家 → [B, E, N, C] → [32, 3, 21, 64]
        combined = torch.stack(adjusted_experts, dim=1)  
        B, E, N, C = combined.shape  # 确认：B=32, E=3, N=21, C=64

        # --------------------------
        # 2. 计算专家的「全局特征」（仅1个特征/专家，避免维度冗余）
        # --------------------------
        # 对 N（节点）和 C（通道）同时求平均 → 每个专家对应1个全局特征值
        # 形状：[B, E, N, C] → mean(dim=2)→[B,E,C] → mean(dim=2)→[B,E]
        expert_global_feat = combined.mean(dim=2).mean(dim=2)  # [32, 3]
        # 确保特征维度匹配门控层输入：将 [B,E] 扩展为 [B,E,input_dim]（这里用重复填充，或更合理的映射）
        # 关键：输入门控层的特征维度必须=input_dim=64，因此将 [32,3] 扩展为 [32,3,64]
        expert_global_feat = expert_global_feat.unsqueeze(-1).repeat(1, 1, C)  # [32,3,64]

        # --------------------------
        # 3. 计算门控分数（确保形状为 [B,E]）
        # --------------------------
        # 重塑特征：[B,E,C] → [B×E, C] → [32×3, 64] = [96,64]
        gate_input = expert_global_feat.view(B * E, C)
        # 门控层输出：[96, 3] → 但我们需要每个专家1个分数，因此取每个专家组的第1个分数
        gate_logits = self.gating(gate_input)  # [96, 3]
        # 按专家分组，每个组取第e个分数（e为专家索引）→ [B,E]
        gate_scores = torch.zeros(B, E, device=gate_logits.device)
        for e in range(E):
            # 第e个专家的分数位置：e*B : (e+1)*B → 取每个组的第e个分数
            gate_scores[:, e] = gate_logits[e*B : (e+1)*B, e]  # [32]

        # 归一化门控分数
        gate_scores = F.softmax(gate_scores, dim=-1)  # [32, 3]（元素数 32×3=96，正确）

        # --------------------------
        # 4. Top-k稀疏化（维度匹配）
        # --------------------------
        topk_val, topk_idx = torch.topk(gate_scores, self.top_k, dim=-1)  # [32, 2]
        # 创建mask：仅top-k专家位置为1
        mask = torch.zeros_like(gate_scores).scatter_(1, topk_idx, 1.0)  # [32, 3]
        # 稀疏分数（归一化，确保sum=1）
        sparse_scores = gate_scores * mask  # [32, 3]
        sparse_scores = sparse_scores / (sparse_scores.sum(dim=-1, keepdim=True) + 1e-9)  # [32, 3]

        # --------------------------
        # 5. 加权融合（重塑维度匹配）
        # --------------------------
        # 重塑稀疏分数：[32,3] → [32,3,1,1]（总元素数 32×3×1×1=96，与输入大小匹配）
        sparse_scores = sparse_scores.view(B, E, 1, 1)  # 此时无维度错误
        # 专家加权融合：[32,3,21,64] * [32,3,1,1] → sum(dim=1) → [32,21,64]
        out = (combined * sparse_scores).sum(dim=1)  # [32,21,64]

        # --------------------------
        # 6. 还原输出维度（与原始专家输入一致）
        # --------------------------
        out = out.permute(0, 2, 1)  # [32,64,21]（匹配 expert_ts 形状）

        # --------------------------
        # 7. 负载均衡损失
        # --------------------------
        load = gate_scores.mean(dim=0)  # [3]
        balance_loss = -(load * torch.log(load + 1e-9)).sum()

        return out, balance_loss
'''
class SecondOrderDiff(nn.Module):
    def __init__(self):
        """
        二阶差分特征提取类
        """
        super().__init__()

    def forward(self, x):
        """
        x: [B, T, D] 输入时间序列
        返回: [B, T, D] 二阶差分特征
        """
        B, C, T = x.shape
        #x_trans = x.permute(0, 2, 1)  # [B, D, T]

        # 复制边界填充
        x_padded = F.pad(x, (1, 1), mode='replicate')  # [B, C, D+2]

        # 定义二阶差分卷积核
        kernel = torch.tensor([1, -2, 1], dtype=torch.float32, device=x.device).view(1, 1, 3)
        kernel = kernel.repeat(C, 1, 1)  # [C, 1, 3]

        # 组卷积计算
        diff2 = F.conv1d(x_padded, kernel, padding=0, groups=C)  # [B, C, D]

        return diff2  # [B, C, D]
# ======================
# DualMoE_Sparse 模型
# ======================
class Dual(nn.Module):
    def __init__(self, device="cuda:0", channel=32, num_nodes=7, seq_len=96, pred_len=96,
                 dropout_n=0.1, d_llm=768, e_layer=1, d_layer=1, d_ff=32, head=8,
                 energy_ratio=0.9, num_experts=4, top_k=3):
        super().__init__()

        self.device = device
        self.channel = channel
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.dropout_n = dropout_n
        self.d_llm = d_llm
        self.e_layer = e_layer
        self.d_layer = d_layer
        self.d_ff = d_ff
        self.head = head
        self.num_experts = num_experts
        self.top_k = top_k
        self.energy_ratio = energy_ratio

        self.normalize_layers = Normalize(self.num_nodes, affine=False).to(self.device)
        self.length_to_feature0 = nn.Linear(self.seq_len, self.channel).to(self.device)
        self.length_to_feature1 = nn.Linear(self.seq_len, self.channel).to(self.device)
        self.length_to_feature2 = nn.Linear(self.seq_len, self.channel).to(self.device)
        self.length_to_feature3 = nn.Linear(self.seq_len, self.channel).to(self.device)
        # Prompt encoder
        self.prompt_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_llm, nhead=self.head, batch_first=True,
            norm_first=True, dropout=self.dropout_n).to(self.device)
        self.prompt_encoder = nn.TransformerEncoder(self.prompt_encoder_layer, num_layers=self.e_layer).to(self.device)

        # Cross-modal
        self.cross = CrossModal(d_model=self.num_nodes, n_heads=1, d_ff=self.d_ff,
                                norm='LayerNorm', attn_dropout=self.dropout_n,
                                dropout=self.dropout_n, pre_norm=True, activation="gelu",
                                res_attention=True, n_layers=1, store_attn=False).to(self.device)

        # Decoder
        self.decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.channel, nhead=self.head, batch_first=True,
            norm_first=True, dropout=self.dropout_n).to(self.device)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, num_layers=self.d_layer).to(self.device)

        # Projection
        self.c_to_length = nn.Linear(self.channel, self.pred_len, bias=True).to(self.device)

        # FFT 动态分解器
        self.FFTdecomposer = FrequencyDecomposer(energy_ratio=energy_ratio)
        
        self.diff_second = SecondOrderDiff()

        # 稀疏门控专家融合
        self.moe = SparseMoE(input_dim=self.channel,  num_experts=self.num_experts, top_k=self.top_k, device=self.device)
    
    def param_num(self):
            return sum([param.nelement() for param in self.parameters()])

    def count_trainable_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, input_data, input_data_mark, embeddings):
        input_data = input_data.float()
        embeddings = embeddings.float()

        # RevIN
        input_data = self.normalize_layers(input_data, 'norm') # [B, L, N]
        #print("inputdata after norm:", input_data.shape)
        # FFT 分解
        low_freq, high_freq = self.FFTdecomposer.batch_fft_energy(input_data)  # [B, L, N]
        
        diff_second = self.diff_second(input_data.permute(0,2,1)).permute(0,2,1) # [B, L, N]
        #print("low_freq:", low_freq.shape, "high_freq:", high_freq.shape)

        # shape: [B, L, N] → [B, N, E] --> # [B, E, N]
        input_data = self.length_to_feature0(input_data.permute(0, 2, 1)).permute(0, 2, 1)
        low_freq = self.length_to_feature1(low_freq.permute(0, 2, 1)).permute(0, 2, 1)
        high_freq = self.length_to_feature2(high_freq.permute(0, 2, 1)).permute(0, 2, 1)
        diff_second = self.length_to_feature3(diff_second.permute(0, 2, 1)).permute(0, 2, 1)
        #print("inputdata after length_to_feature:", input_data.shape)
        #print("low_freq after length_to_feature:", low_freq.shape, "high_freq after length_to_feature:", high_freq.shape)
        # embeddings: [B, E, N]
        embeddings = embeddings.float() # [B, E, N, 1] 32, 768, 21, 1
        #print("embeddings before prompt encoder:", embeddings.shape)
        embeddings = embeddings.squeeze(-1) # [B, E, N]
        save_prompt_embeddings = embeddings
        #print("embeddings after squeeze:", embeddings.shape)
        embeddings = embeddings.permute(0,2,1) # [B, N, E]
        embeddings = self.prompt_encoder(embeddings) # [B, N, E]
        embeddings = embeddings.permute(0,2,1) # [B, E, N]
        #print("embeddings after permute:", embeddings.shape)

        # Cross-modal experts
        expert_ts = self.cross(input_data, embeddings, embeddings) + input_data
        expert_low = self.cross(low_freq, embeddings, embeddings) + low_freq
        expert_high = self.cross(high_freq, embeddings, embeddings) + high_freq
        expert_diff = self.cross(diff_second, embeddings, embeddings) + diff_second
        # 专家列表
        #print("expert_ts:", expert_ts.shape, "expert_low:", expert_low.shape, "expert_high:", expert_high.shape)
        # 稀疏门控融合
        fused, balance_loss = self.moe([expert_ts, expert_low, expert_high, expert_diff])
        fused = fused.permute(0, 2, 1) #+ input_data.permute(0,2,1) # [B, N, C]

        # Decoder
        dec_out = self.decoder(fused, fused)
        dec_out = self.c_to_length(dec_out)  # [B, N, L]
        dec_out = dec_out.permute(0, 2, 1)   # [B, L, N]

        # RevIN 反归一化
        dec_out = self.normalize_layers(dec_out, 'denorm')

        return dec_out, save_prompt_embeddings, balance_loss
