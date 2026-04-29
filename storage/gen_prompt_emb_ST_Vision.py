import torch
import torch.nn as nn
from transformers import GPT2Tokenizer, GPT2Model

import torch
import torch.nn as nn
from transformers import GPT2Tokenizer, GPT2Model

class GenPromptEmb(nn.Module):
    def __init__(
        self,
        data_path='FRED',
        model_name='/home/wjb/TimeCMA/Embeddings/gpt2',
        device='cuda:0',
        input_len=96,
        d_model=768,
        layer=12,
        divide='train',
        patch_size = 4
    ):
        super(GenPromptEmb, self).__init__()
        self.data_path = data_path
        self.device = device
        self.input_len = input_len
        self.model_name = model_name
        self.d_model = d_model
        self.layer = layer
        self.len = self.input_len - 1
        self.tokenizer = GPT2Tokenizer.from_pretrained('/home/wjb/TimeCMA_Vision/MPL_MOE/Embeddings/gpt2')
        self.model = GPT2Model.from_pretrained('/home/wjb/TimeCMA_Vision/MPL_MOE/Embeddings/gpt2').to(self.device)
        self.patch_size = patch_size
        #self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        #self.model = GPT2Model.from_pretrained(model_name).to(self.device)
    
    # 序列分块（与之前一致）
    def _split_into_patches(self, series):
        T = series.shape[0]
        num_patches = T // self.patch_size
        patches = [series[i*self.patch_size : (i+1)*self.patch_size] for i in range(num_patches)]
        return patches
    
    # 计算单个patch的局部特征（与之前一致）
    def _compute_patch_features(self, patch):
        patch = patch.flatten()
        t = torch.arange(len(patch), device=self.device)
        
        # 1. 局部趋势特征
        X = torch.stack([t, torch.ones_like(t)], dim=1).float()
        y = patch.float().unsqueeze(1)
        XTX = X.T @ X
        XTY = X.T @ y
        try:
            slope, _ = torch.linalg.solve(XTX, XTY)
            linear_slope = slope.item()
        except:
            linear_slope = 0.0
        
        # 二次项系数
        quadratic_coef = 0.0
        if len(patch) >= 3:
            X_quad = torch.stack([t**2, t, torch.ones_like(t)], dim=1).float()
            XTX_quad = X_quad.T @ X_quad
            XTY_quad = X_quad.T @ y
            try:
                quad_coef, _, _ = torch.linalg.solve(XTX_quad, XTY_quad)
                quadratic_coef = quad_coef[0].item()
            except:
                pass
        
        # 2. 局部波动性特征
        mean_val = patch.mean().item()
        std_val = patch.std().item()
        var_val = patch.var().item()
        cv_val = std_val / mean_val if mean_val != 0 else 0.0
        
        # 3. 局部形态特征
        max_val = patch.max().item()
        min_val = patch.min().item()
        peak_valley_ratio = max_val / min_val if min_val != 0 else 0.0
        max_pos_ratio = (torch.argmax(patch) / len(patch)).item()
        min_pos_ratio = (torch.argmin(patch) / len(patch)).item()
        
        # 相邻差值特征
        diffs = torch.diff(patch)
        mean_diff = diffs.mean().item() if len(diffs) > 0 else 0.0
        std_diff = diffs.std().item() if len(diffs) > 0 else 0.0
        
        # 4. 局部自相关特征
        acf_lag1 = 0.0
        if len(patch) >= 2:
            acf_lag1 = torch.corrcoef(torch.stack([patch[:-1], patch[1:]]))[0, 1].item()
        
        return {
            "linear_slope": linear_slope,
            "quadratic_coef": quadratic_coef,
            "std": std_val,
            "var": var_val,
            "cv": cv_val,
            "peak_valley_ratio": peak_valley_ratio,
            "max_pos_ratio": max_pos_ratio,
            "min_pos_ratio": min_pos_ratio,
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "acf_lag1": acf_lag1
        }
    
    def _prepare_prompt(self, input_template, in_data, in_data_mark, i, j,
                        fft_low, fft_high, smooth_score, edge_score):
        # ===== 1. 原始时序值 =====
        values = in_data[i, :, j].flatten().tolist()
        values_str = ", ".join([str(float(value)) for value in values])

        # 趋势
        trends = torch.sum(torch.diff(in_data[i, :, j].flatten()))
        trends_str = f"{trends.item():.4f}"

        # ===== 2. 日期信息 =====
        if self.data_path in ['FRED', 'ILI']:
            start_date = f"{int(in_data_mark[i, 0, 2]):02d}/{int(in_data_mark[i, 0, 1]):02d}/{int(in_data_mark[i, 0, 0]):04d}"
            end_date = f"{int(in_data_mark[i, self.len, 2]):02d}/{int(in_data_mark[i, self.len, 1]):02d}/{int(in_data_mark[i, self.len, 0]):04d}"
        elif self.data_path in ['ETTh1', 'ETTh2', 'ECL', 'milan_internet']:
            start_date = f"{int(in_data_mark[i, 0, 2]):02d}/{int(in_data_mark[i, 0, 1]):02d}/{int(in_data_mark[i, 0, 0]):04d} {int(in_data_mark[i, 0, 4]):02d}:00"
            end_date = f"{int(in_data_mark[i, self.len, 2]):02d}/{int(in_data_mark[i, self.len, 1]):02d}/{int(in_data_mark[i, self.len, 0]):04d} {int(in_data_mark[i, self.len, 4]):02d}:00"
        else:  # ETTm1, ETTm2, Weather
            start_date = f"{int(in_data_mark[i, 0, 2]):02d}/{int(in_data_mark[i, 0, 1]):02d}/{int(in_data_mark[i, 0, 0]):04d} {int(in_data_mark[i, 0, 4]):02d}:{int(in_data_mark[i, 0, 5]):02d}"
            end_date = f"{int(in_data_mark[i, self.len, 2]):02d}/{int(in_data_mark[i, self.len, 1]):02d}/{int(in_data_mark[i, self.len, 0]):04d} {int(in_data_mark[i, self.len, 4]):02d}:{int(in_data_mark[i, self.len, 5]):02d}"

        # ===== 3. FFT 特征 =====
        low_mag = float(torch.norm(fft_low[i, :, j]))
        high_mag = float(torch.norm(fft_high[i, :, j]))
        low_str = f"{low_mag:.4f}"
        high_str = f"{high_mag:.4f}"

        # ===== 4. 视觉特征（灰度 + 二阶差分） =====
        smooth_str = f"{smooth_score:.4f}"
        edge_str = f"{edge_score:.4f}"


        # 初始化特征列表（每个特征对应一个patch值列表）
        feature_lists = {
            "linear_slope": [],
            "quadratic_coef": [],
            "std": [],
            "var": [],
            "cv": [],
            "peak_valley_ratio": [],
            "max_pos_ratio": [],
            "min_pos_ratio": [],
            "mean_diff": [],
            "std_diff": [],
            "acf_lag1": [],
        }


        series = in_data[i, :, j].flatten()
        patches = self._split_into_patches(series)
        num_patches = len(patches)

        # 收集每个patch的特征值
        for patch in patches:
            feats = self._compute_patch_features(patch)
            for key in feature_lists.keys():
                feature_lists[key].append(f"{feats[key]:.4f}")  # 保留4位小数

        # 定义一个辅助函数：如果列表只有一个元素，直接返回该元素；否则返回带方括号的字符串
        fmt = lambda lst: lst[0] if len(lst) == 1 else f"[{', '.join(lst)}]"

        # --- 第一部分：近期特征 (Closeness) ---
        linear_slopes_str = fmt(feature_lists['linear_slope'])
        quadratic_coefs_str = fmt(feature_lists['quadratic_coef'])
        stds_str = fmt(feature_lists['std'])
        var_str = fmt(feature_lists['var'])
        cvs_str = fmt(feature_lists['cv'])
        peak_ratios_str = fmt(feature_lists['peak_valley_ratio'])
        max_pos_str = fmt(feature_lists['max_pos_ratio'])
        min_pos_str = fmt(feature_lists['min_pos_ratio'])
        mean_diffs_str = fmt(feature_lists['mean_diff'])
        std_diffs_str = fmt(feature_lists['std_diff'])
        acf_lag1_str = fmt(feature_lists['acf_lag1'])


        # ===== 5. 构造 Prompt =====
        in_prompt = input_template.replace("value1, ..., valuen", values_str)
        in_prompt = in_prompt.replace("Trends", trends_str)
        in_prompt = in_prompt.replace("LowMag", low_str).replace("HighMag", high_str)
        # in_prompt = in_prompt.replace("SmoothScore", smooth_str).replace("EdgeScore", edge_str)
        in_prompt = in_prompt.replace("[t1]", start_date).replace("[t2]", end_date)

        # 下面的时间描述统计特征的替换
        in_prompt = in_prompt.replace("c_patch_num", str(num_patches))
        
        in_prompt = in_prompt.replace("c_LinearSlopes", linear_slopes_str)
        in_prompt = in_prompt.replace("c_QuadraticCoefs", quadratic_coefs_str)
        in_prompt = in_prompt.replace("c_StdValues", stds_str)
        in_prompt = in_prompt.replace("c_VarValues", var_str)
        in_prompt = in_prompt.replace("c_CVValues", cvs_str)
        in_prompt = in_prompt.replace("c_PeakRatios", peak_ratios_str)
        in_prompt = in_prompt.replace("c_MaxPosRatios", max_pos_str)
        in_prompt = in_prompt.replace("c_MinPosRatios", min_pos_str)
        in_prompt = in_prompt.replace("c_MeanDiffs", mean_diffs_str)
        in_prompt = in_prompt.replace("c_StdDiffs", std_diffs_str)
        in_prompt = in_prompt.replace("c_ACFLag1", acf_lag1_str)

        # print(in_prompt)

        tokenized_prompt = self.tokenizer.encode(in_prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        return tokenized_prompt

    def forward(self, tokenized_prompt):
        with torch.no_grad():
            prompt_embeddings = self.model(tokenized_prompt).last_hidden_state
        return prompt_embeddings

    def generate_embeddings(self, in_data, in_data_mark):
        # ===== Prompt 模板字典 =====
        input_templates = {
            'FRED': "From [t1] to [t2], the values were value1, ..., valuen every month, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ILI': "From [t1] to [t2], the values were value1, ..., valuen every week, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ETTh1': "From [t1] to [t2], the values were value1, ..., valuen every hour, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ETTh2': "From [t1] to [t2], the values were value1, ..., valuen every hour, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ECL': "From [t1] to [t2], the values were value1, ..., valuen every hour, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ETTm1': "From [t1] to [t2], the values were value1, ..., valuen every 15 minutes, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'ETTm2': "From [t1] to [t2], the values were value1, ..., valuen every 15 minutes, the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'Weather': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore.",
            'milan_internet_ST': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'milan_sms_ST': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'trentino_internet_ST': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'trentino_sms_ST': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'trentino_call_ST': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            # 时间描述w/o统计特征
            'milan_internet_ST_wo_ts_statics': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " ,
            'milan_sms_ST_wo_ts_statics': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " ,
            'trentino_internet_ST_wo_ts_statics': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " ,
            'trentino_sms_ST_wo_ts_statics': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " ,

            # w/o时间描述
            'milan_internet_ST_wo_ts': "In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " ,
            'milan_sms_ST_wo_ts': "In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " ,
            'trentino_internet_ST_wo_ts': "In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " ,
            'trentino_sms_ST_wo_ts': "In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " ,

            # w/o频域描述
            'milan_internet_ST_wo_fs': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'milan_sms_ST_wo_fs': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'trentino_internet_ST_wo_fs': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'trentino_sms_ST_wo_fs': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. Visually, the smoothness was SmoothScore and the edge intensity was EdgeScore. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            # wo v描述
            'milan_internet_ST_wo_vs': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'milan_sms_ST_wo_vs': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'trentino_internet_ST_wo_vs': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",

            'trentino_sms_ST_wo_vs': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. the total trend value was Trends. In the frequency domain, the low-frequency magnitude was LowMag, and the high-frequency magnitude was HighMag. " +
            "The sequence was divided into patch_num pieces. The linear slope across patches were c_LinearSlopes. " +
            "quadratic coefficient across patches were c_QuadraticCoefs. " +
            "standard deviation across patches were c_StdValues. " +
            "variances across patches: c_VarValues. " +
            "coefficient of variation across patches were c_CVValues. " +
            "peak-valley ratio across patches were c_PeakRatios. " +
            "max position ratio across patches were c_MaxPosRatios. " +
            "min position ratio across patches were c_MinPosRatios. " +
            "mean difference across patches were c_MeanDiffs. " +
            "standard deviations of differences across patches were c_StdDiffs. " +
            "1st-order autocorrelation across patches were c_ACFLag1.",
        }

        input_template = input_templates.get(self.data_path, input_templates['FRED'])

        tokenized_prompts = []
        max_token_count = 0

        # ===== 提取时域 + 频域 + 视觉特征 =====
        fft_all = torch.fft.fft(in_data, dim=1)   # [B, T, C]
        half_len = in_data.shape[1] // 2
        fft_low = fft_all[:, :half_len, :]  # 低频部分
        fft_high = fft_all[:, half_len:, :] # 高频部分

        for i in range(len(in_data)):
            for j in range(in_data.shape[2]):
                # 视觉特征：二阶差分
                series = in_data[i, :, j]
                diff2 = torch.diff(series, n=2)
                smooth_score = diff2.abs().mean().item()
                edge_score = diff2.abs().std().item()

                tokenized_prompt = self._prepare_prompt(
                    input_template, in_data, in_data_mark, i, j,
                    fft_low, fft_high, smooth_score, edge_score
                ).to(self.device)

                max_token_count = max(max_token_count, tokenized_prompt.shape[1])
                tokenized_prompts.append((i, tokenized_prompt.to(self.device), j))

        # ===== 存储嵌入 =====
        in_prompt_emb = torch.zeros((len(in_data), max_token_count, self.d_model, in_data.shape[2]),
                                    dtype=torch.float32, device=self.device)

        for i, tokenized_prompt, j in tokenized_prompts:
            prompt_embeddings = self.forward(tokenized_prompt)
            padding_length = max_token_count - tokenized_prompt.shape[1]
            if padding_length > 0:
                last_token_embedding = prompt_embeddings[:, -1, :].unsqueeze(1)
                padding = last_token_embedding.repeat(1, padding_length, 1)
                prompt_embeddings_padded = torch.cat([prompt_embeddings, padding], dim=1)
            else:
                prompt_embeddings_padded = prompt_embeddings

            in_prompt_emb[i, :max_token_count, :, j] = prompt_embeddings_padded

        # 返回最后 token 的 embedding
        last_token_emb = in_prompt_emb[:, max_token_count - 1:max_token_count, :, :]
        return last_token_emb.squeeze()







#原始模版：
'''
class GenPromptEmb(nn.Module):
    def __init__(
        self,
        data_path = 'FRED',
        model_name = '/home/hour/hr/Hour/TimeMachine-main/TimeCMA/Embeddings/gpt2',
        device = 'cuda:0',
        input_len = 96,
        d_model = 768,
        layer = 12,
        divide = 'train'
    ):  
        super(GenPromptEmb, self).__init__()
        self.data_path = data_path
        self.device = device
        self.input_len =  input_len
        self.model_name = model_name
        self.d_model = d_model
        self.layer = layer
        self.len = self.input_len-1
        
        self.tokenizer = GPT2Tokenizer.from_pretrained('/home/hour/hr/Hour/TimeMachine-main/TimeCMA/Embeddings/gpt2')
        self.model = GPT2Model.from_pretrained('/home/hour/hr/Hour/TimeMachine-main/TimeCMA/Embeddings/gpt2').to(self.device)

    def _prepare_prompt(self, input_template, in_data, in_data_mark, i, j):
        # Time series value
        values = in_data[i, :, j].flatten().tolist()  # [L].
        values_str = ", ".join([str(int(value)) for value in values])

        # Last token
        trends = torch.sum(torch.diff(in_data[i, :, j].flatten()))
        trends_str = f"{trends.item():0f}"
        
        # Date
        if self.data_path in ['FRED', 'ILI']:
            start_date = f"{int(in_data_mark[i,0,2]):02d}/{int(in_data_mark[i,0,1]):02d}/{int(in_data_mark[i,0,0]):04d}"
            end_date = f"{int(in_data_mark[i,self.len,2]):02d}/{int(in_data_mark[i,self.len,1]):02d}/{int(in_data_mark[i,self.len,0]):04d}"
        elif self.data_path in ['ETTh1', 'ETTh2', 'ECL']:
            start_date = f"{int(in_data_mark[i,0,2]):02d}/{int(in_data_mark[i,0,1]):02d}/{int(in_data_mark[i,0,0]):04d} {int(in_data_mark[i,0,4]):02d}:00"
            end_date = f"{int(in_data_mark[i,self.len,2]):02d}/{int(in_data_mark[i,self.len,1]):02d}/{int(in_data_mark[i,self.len,0]):04d} {int(in_data_mark[i,self.len,4]):02d}:00"
        else: # ETTm1, ETTm2, Weather
            start_date = f"{int(in_data_mark[i,0,2]):02d}/{int(in_data_mark[i,0,1]):02d}/{int(in_data_mark[i,0,0]):04d} {int(in_data_mark[i,0,4]):02d}:{int(in_data_mark[i,0,5]):02d}"
            end_date = f"{int(in_data_mark[i,self.len,2]):02d}/{int(in_data_mark[i,self.len,1]):02d}/{int(in_data_mark[i,self.len,0]):04d} {int(in_data_mark[i,self.len,4]):02d}:{int(in_data_mark[i,self.len,5]):02d}"

        # Prompt
        in_prompt = input_template.replace("value1, ..., valuen", values_str)
        in_prompt = in_prompt.replace("Trends", trends_str)
        in_prompt = in_prompt.replace("[t1]", start_date).replace("[t2]", end_date)
        # print("in_prompt: ", in_prompt)

        tokenized_prompt = self.tokenizer.encode(in_prompt, return_tensors="pt").to(self.device)
        return tokenized_prompt

    def forward(self, tokenized_prompt):
        with torch.no_grad():
            prompt_embeddings = self.model(tokenized_prompt).last_hidden_state
        return prompt_embeddings

    def generate_embeddings(self, in_data, in_data_mark):
            input_templates = {
                'FRED': "From [t1] to [t2], the values were value1, ..., valuen every month. The total trend value was Trends",
                'ILI': "From [t1] to [t2], the values were value1, ..., valuen every week. The total trend value was Trends",
                'ETTh1': "From [t1] to [t2], the values were value1, ..., valuen every hour. The total trend value was Trends",
                'ETTh2': "From [t1] to [t2], the values were value1, ..., valuen every hour. The total trend value was Trends",
                'ECL': "From [t1] to [t2], the values were value1, ..., valuen every hour. The total trend value was Trends",
                'ETTm1': "From [t1] to [t2], the values were value1, ..., valuen every 15 minutes. The total trend value was Trends",
                'ETTm2': "From [t1] to [t2], the values were value1, ..., valuen every 15 minutes. The total trend value was Trends",
                'Weather': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. The total trend value was Trends"
            }

            input_template = input_templates.get(self.data_path, input_templates['FRED'])
            
            tokenized_prompts = []
            max_token_count = 0
            for i in range(len(in_data)):
                for j in range(in_data.shape[2]):
                    tokenized_prompt = self._prepare_prompt(input_template, in_data, in_data_mark, i, j).to(self.device)
                    max_token_count = max(max_token_count, tokenized_prompt.shape[1])
                    tokenized_prompts.append((i, tokenized_prompt.to(self.device), j))

            in_prompt_emb = torch.zeros((len(in_data), max_token_count, self.d_model, in_data.shape[2]), dtype=torch.float32, device=self.device)

            for i, tokenized_prompt, j in tokenized_prompts:
                prompt_embeddings = self.forward(tokenized_prompt)
                padding_length = max_token_count - tokenized_prompt.shape[1]
                if padding_length > 0:
                    last_token_embedding = prompt_embeddings[:, -1, :].unsqueeze(1)
                    padding = last_token_embedding.repeat(1, padding_length, 1)
                    prompt_embeddings_padded = torch.cat([prompt_embeddings, padding], dim=1)
                else:
                    prompt_embeddings_padded = prompt_embeddings
                        
                in_prompt_emb[i, :max_token_count, :, j] = prompt_embeddings_padded
                last_token_emb = in_prompt_emb[:, max_token_count-1:max_token_count, :, :]
                last_token_emb = last_token_emb.squeeze()

            return last_token_emb
'''