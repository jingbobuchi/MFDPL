import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from utils.tools import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from utils.timefeatures import time_features
import warnings
import h5py
warnings.filterwarnings('ignore')

class Dataset_ST_Vision_LLM_for_few_shot(Dataset):
    def __init__(self, root_path="/api/wjb/TimeCMA_Vision/dataset/ST_Vision_LLM_datasets/Milan_internet/", flag='train', size=None,
                 features='M', data_path='ECL',
                 target='node_54_54', scale=True, timeenc=0, freq='h',patch_len=4,percent=100):
        # size [seq_len, label_len, pred_len]
        # info
        self.percent = percent
        self.patch_len = patch_len
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # 【关键修改 1】定义步长 (Stride)
        # 对应 dataset_sft_single.py 中的 setp_len = input_len + output_len
        # 使样本之间互不重叠
        self.step_len = self.seq_len + self.pred_len

        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        self.flag = flag

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.embed_path = f"/home/wjb/TimeCMA_Vision/Embeddings/{'_'.join(self.data_path.split('_')[:5])}/{flag}/"
        print("embedding path:"+self.embed_path)
        # if not data_path.endswith('.csv'):
        #     data_path_file = data_path
        #     data_path += '_interpolated.csv' 
        # self.data_path = os.path.join(root_path, data_path)
        # self.data_path_file = data_path_file

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()

        # -------------------------- 修改点 1：根据 flag 读取对应的 CSV 文件 --------------------------
        # 假设文件命名规则为：{前缀}_{flag}.csv，例如 Milan_train.csv
        file_name = f"{self.flag}.csv"
        file_path = os.path.join(self.root_path, file_name)

        df_raw = pd.read_csv(file_path)
        
        # 将date列转换为datetime类型（关键：用于日期筛选）
        df_raw['datetime'] = pd.to_datetime(df_raw['datetime'], format='%Y-%m-%d %H:%M:%S')  # 适配你的datetime格式

        # -------------------------- 【新增修改 1】实现仓库中的 Ratio 截断逻辑 --------------------------
        # 对应 dataset_sft_single.py 中的: max_steps = max(input_len + output_len, int(total_steps * ratio))
        if self.set_type == 0 and self.percent < 100:  # 仅对训练集且比例小于100%时生效
            total_steps = len(df_raw)
            min_steps = self.seq_len + self.pred_len  # 至少保留一个完整样本的长度
            keep_steps = int(total_steps * self.percent / 100)
            
            # 取最大值保证至少能跑，取最小值防止越界
            actual_steps = max(min_steps, keep_steps)
            actual_steps = min(actual_steps, total_steps)
            
            print(f"Applying ratio {self.percent}%: Truncating training data from {total_steps} to {actual_steps} steps.")
            df_raw = df_raw.iloc[:actual_steps].copy()

        # # 3. 处理训练集的percent参数（如需按比例截取训练集）
        # if self.set_type == 0:  # 仅对训练集生效
        #     original_train_length = border2s[0] - border1s[0]
        #     new_train_length = original_train_length * self.percent // 100
        #     border2s[0] = border1s[0] + new_train_length  # 按比例调整训练集结束边界

        # 4. 获取当前划分（train/val/test）的边界
        border1 = 0
        border2 = len(df_raw)

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('datetime')
        df_raw = df_raw[['datetime'] + cols + [self.target]]
        # print(cols)
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        # -------------------------- 修改点 3：归一化逻辑 (重要) --------------------------
        if self.scale:
            print("开始归一化");
            if self.set_type == 0:  # 如果是 Train 集
                # 在当前数据上 fit
                train_data = df_data.values[border1:border2]
                self.scaler.fit(train_data)
                data = self.scaler.transform(df_data.values)
                # print("训练集的scaler均值")
                # print(self.scaler.mean)

                # print("训练集的scaler方差")
                # print(self.scaler.std)
            else:
                # 如果是 Val 或 Test 集
                train_file = os.path.join(self.root_path, f"train.csv")
                
                if os.path.exists(train_file):
                    df_train = pd.read_csv(train_file)
                    # -------------------------- 【新增修改 2】归一化时训练集也需同步截断 --------------------------
                    # 为了保持一致性，Scaler 应该只拟合“可见”的那部分训练数据
                    if self.percent < 100:
                        train_total_steps = len(df_train)
                        train_min_steps = self.seq_len + self.pred_len
                        train_keep_steps = int(train_total_steps * self.percent / 100)
                        train_actual_steps = max(train_min_steps, train_keep_steps)
                        train_actual_steps = min(train_actual_steps, train_total_steps)
                        print(f"Applying ratio {self.percent}%: Truncating training data from {train_total_steps} to {train_actual_steps} steps.")
                        df_train = df_train.iloc[:train_actual_steps].copy()
                    # --------------------------------------------------------------------------------------

                    # 提取训练集对应特征列
                    train_cols = list(df_train.columns)
                    if self.target in train_cols: train_cols.remove(self.target)
                    if 'datetime' in train_cols: train_cols.remove('datetime')
                    
                    df_train = df_train[['datetime'] + train_cols + [self.target]]
                    
                    if self.features == 'M' or self.features == 'MS':
                        df_train_data = df_train[df_train.columns[1:]]
                    else:
                        df_train_data = df_train[[self.target]]
                    
                    self.scaler.fit(df_train_data.values)
                    # print("val集的scaler均值")
                    # print(self.scaler.mean)

                    # print("val的scaler方差")
                    # print(self.scaler.std)
                    data = self.scaler.transform(df_data.values)
                else:
                    print(f"Warning: 无法找到训练集文件 {train_file} 进行 Scaler 拟合，将跳过归一化或使用默认值！")
                    data = df_data.values
        else:
            data = df_data.values

        df_stamp = df_raw[['datetime']][border1:border2]
        df_stamp['datetime'] = pd.to_datetime(df_stamp.datetime)
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.datetime.apply(lambda row: row.year)
            df_stamp['month'] = df_stamp.datetime.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.datetime.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.datetime.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.datetime.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.datetime.apply(lambda row: row.minute)
            data_stamp = df_stamp.drop(['datetime'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['datetime'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index * self.step_len
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        embeddings_stack = []
        # for n in range(self.num_nodes):
        # print("embed_path in __getitem__:", self.embed_path)
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")
                
        embeddings = torch.stack(embeddings_stack, dim=-1)
        # print("Shape of embeddings: " ,embeddings.shape)
        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings

    def __len__(self):
        # 不重叠窗口长度计算
        total_len = len(self.data_x)
        if total_len < self.step_len:
            return 0
        return (total_len - self.step_len) // self.step_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

# 用于匹配ST——Vision——LLM的数据格式
class Dataset_ST_Vision_LLM(Dataset):
    def __init__(self, root_path="/api/wjb/TimeCMA_Vision/dataset/ST_Vision_LLM_datasets/Milan_internet/", flag='train', size=None,
                 features='M', data_path='ECL',
                 target='node_54_54', scale=True, timeenc=0, freq='h',patch_len=4,percent=100):
        # size [seq_len, label_len, pred_len]
        # info
        self.percent = percent
        self.patch_len = patch_len
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # 【关键修改 1】定义步长 (Stride)
        # 对应 dataset_sft_single.py 中的 setp_len = input_len + output_len
        # 使样本之间互不重叠
        self.step_len = self.seq_len + self.pred_len

        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        self.flag = flag

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.embed_path = f"/home/wjb/TimeCMA_Vision/Embeddings/{self.data_path}/{flag}/"

        # if not data_path.endswith('.csv'):
        #     data_path_file = data_path
        #     data_path += '_interpolated.csv' 
        # self.data_path = os.path.join(root_path, data_path)
        # self.data_path_file = data_path_file

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()

        # -------------------------- 修改点 1：根据 flag 读取对应的 CSV 文件 --------------------------
        # 假设文件命名规则为：{前缀}_{flag}.csv，例如 Milan_train.csv
        file_name = f"{self.flag}.csv"
        file_path = os.path.join(self.root_path, file_name)

        df_raw = pd.read_csv(file_path)
        
        # 将date列转换为datetime类型（关键：用于日期筛选）
        df_raw['datetime'] = pd.to_datetime(df_raw['datetime'], format='%Y-%m-%d %H:%M:%S')  # 适配你的datetime格式

        # # 3. 处理训练集的percent参数（如需按比例截取训练集）
        # if self.set_type == 0:  # 仅对训练集生效
        #     original_train_length = border2s[0] - border1s[0]
        #     new_train_length = original_train_length * self.percent // 100
        #     border2s[0] = border1s[0] + new_train_length  # 按比例调整训练集结束边界

        # 4. 获取当前划分（train/val/test）的边界
        border1 = 0
        border2 = len(df_raw)

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('datetime')
        df_raw = df_raw[['datetime'] + cols + [self.target]]
        # print(cols)
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        # -------------------------- 修改点 3：归一化逻辑 (重要) --------------------------
        if self.scale:
            print("开始归一化");
            if self.set_type == 0:  # 如果是 Train 集
                # 在当前数据上 fit
                train_data = df_data.values[border1:border2]
                self.scaler.fit(train_data)
                data = self.scaler.transform(df_data.values)
                # print("训练集的scaler均值")
                # print(self.scaler.mean)

                # print("训练集的scaler方差")
                # print(self.scaler.std)
            else:
                # 如果是 Val 或 Test 集
                train_file = os.path.join(self.root_path, f"train.csv")
                
                if os.path.exists(train_file):
                    df_train = pd.read_csv(train_file)
                    # 提取训练集对应特征列
                    train_cols = list(df_train.columns)
                    if self.target in train_cols: train_cols.remove(self.target)
                    if 'datetime' in train_cols: train_cols.remove('datetime')
                    
                    df_train = df_train[['datetime'] + train_cols + [self.target]]
                    
                    if self.features == 'M' or self.features == 'MS':
                        df_train_data = df_train[df_train.columns[1:]]
                    else:
                        df_train_data = df_train[[self.target]]
                    
                    self.scaler.fit(df_train_data.values)
                    # print("val集的scaler均值")
                    # print(self.scaler.mean)

                    # print("val的scaler方差")
                    # print(self.scaler.std)
                    data = self.scaler.transform(df_data.values)
                else:
                    print(f"Warning: 无法找到训练集文件 {train_file} 进行 Scaler 拟合，将跳过归一化或使用默认值！")
                    data = df_data.values
        else:
            data = df_data.values

        df_stamp = df_raw[['datetime']][border1:border2]
        df_stamp['datetime'] = pd.to_datetime(df_stamp.datetime)
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.datetime.apply(lambda row: row.year)
            df_stamp['month'] = df_stamp.datetime.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.datetime.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.datetime.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.datetime.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.datetime.apply(lambda row: row.minute)
            data_stamp = df_stamp.drop(['datetime'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['datetime'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index * self.step_len
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        embeddings_stack = []
        # for n in range(self.num_nodes):
        # print("embed_path in __getitem__:", self.embed_path)
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")
                
        embeddings = torch.stack(embeddings_stack, dim=-1)
        # print("Shape of embeddings: " ,embeddings.shape)
        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings

    def __len__(self):
        # 不重叠窗口长度计算
        total_len = len(self.data_x)
        if total_len < self.step_len:
            return 0
        return (total_len - self.step_len) // self.step_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_MI_P2MFS_1210(Dataset):
    def __init__(self, root_path="/api/wjb/TimeCMA_Vision/dataset/P2MFS_datasets/processed/", flag='train', size=None,
                 features='M', data_path='ECL',
                 target='OT', scale=True, timeenc=0, freq='h',
                 patch_len=16,percent=100,model_name="gpt2", period_size=3):
        # size [seq_len, label_len, pred_len]
        # info
        self.percent = percent
        self.patch_len = patch_len
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        self.period_size = period_size

        self.start_idx = max(self.seq_len, self.period_size * 24)

        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path

        # self.data_path = os.path.join(root_path, data_path)
        # self.data_path = os.path.join(self.data_path, data_path+'-call.csv')

        self.data_path_file = self.data_path + '_call'

        self.data_path = os.path.join(self.data_path, data_path+'-call.csv')

        self.model_name = model_name
        self.embed_path = f"/api/wjb/TimeCMA_Vision/Embeddings/{self.data_path_file}/{flag}/"

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        # 将date列转换为datetime类型（关键：用于日期筛选）
        df_raw['datetime'] = pd.to_datetime(df_raw['datetime'], format='%Y-%m-%d %H:%M:%S')  # 适配你的datetime格式

        # 将date列转换为datetime类型（关键：用于日期筛选）
        df_raw['datetime'] = pd.to_datetime(df_raw['datetime'], format='%Y-%m-%d %H:%M:%S')

        df_raw = df_raw.sort_values('datetime').reset_index(drop=True)

        # =========================================================================
        # 1. 计算可用样本总数 (Align with misc.py logic)
        # =========================================================================
        # 原始长度
        total_raw_len = len(df_raw)
        
        # 可用样本总数 = 总长度 - 起始无效段 - 预测未来段
        # misc.py: range(start_idx, len - out_dim)
        num_samples = total_raw_len - self.start_idx - self.pred_len
        
        if num_samples <= 0:
            raise ValueError(f"数据量太少，不足以构建历史回溯特征。Total: {total_raw_len}, Start_idx: {self.start_idx}")
        
        # =========================================================================
        # 2. 划分数据集 (基于 num_samples 进行划分)
        # =========================================================================
        test_num = 14 * 24
        val_num = 7 * 24
        train_num = num_samples - val_num - test_num

        # 边界定义 (0 到 num_samples)
        train_start = 0
        train_end = train_num
        
        val_start = train_num
        val_end = train_num + val_num
        
        test_start = train_num + val_num
        test_end = num_samples # 也就是 train_num + val_num + test_num

        # 比例截断 (仅针对训练集)
        if self.set_type == 0 and self.percent < 100:
            train_end = train_start + int((train_end - train_start) * self.percent / 100)

        # 选择当前 flag 对应的范围
        if self.set_type == 0:   # Train
            self.sample_begin = train_start
            self.sample_end = train_end
        elif self.set_type == 1: # Val
            self.sample_begin = val_start
            self.sample_end = val_end
        else:                    # Test
            self.sample_begin = test_start
            self.sample_end = test_end

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('datetime')
        df_raw = df_raw[['datetime'] + cols + [self.target]]
        # print(cols)
        
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[:-test_num]
            self.scaler.fit(train_data.values)
            # print(self.scaler.mean_)
            # exit()
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['datetime']]
        df_stamp['datetime'] = pd.to_datetime(df_stamp.datetime)
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.datetime.apply(lambda row: row.year)
            df_stamp['month'] = df_stamp.datetime.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.datetime.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.datetime.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.datetime.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.datetime.apply(lambda row: row.minute)
            data_stamp = df_stamp.drop(['datetime'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['datetime'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data
        self.data_y = data
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        # 1. 映射到“可用样本”集合中的索引
        sample_idx_in_valid_set = self.sample_begin + index
        # 2. 映射到“原始数据 (df_raw)”中的绝对索引 (时间 t)
        # 所以 第0个可用样本 对应 原始数据的 start_idx 行
        absolute_idx = self.start_idx + sample_idx_in_valid_set

        # 3. 构建特征 (完全复刻 process_isolated_esm_position 逻辑)
        
        # Closeness: [t-1, t-2, t-3]
        xc_indices = [absolute_idx - c for c in range(self.seq_len, 0, -1)]
        seq_xc = self.data_x[xc_indices]

        # Periodicity: [t-24, t-48, t-72]
        xp_indices = [absolute_idx - p * 24 for p in range(self.period_size, 0, -1)]
        seq_xp = self.data_x[xp_indices]

        # Label/Target: [t, t+1, ..., t+pred_len-1]
        seq_y = self.data_y[absolute_idx : absolute_idx + self.pred_len]

        # Time Stamps
        # seq_x_mark = self.data_stamp[absolute_idx - self.seq_len : absolute_idx] # 简单取前一段时间作为mark
        # 直接使用上面的正序 indices 提取，确保时间戳和数据严格对应
        seq_xc_mark = self.data_stamp[xc_indices]
        seq_xp_mark = self.data_stamp[xp_indices]
        seq_y_mark = self.data_stamp[absolute_idx : absolute_idx + self.pred_len]

        embeddings_stack = []
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")
                
        embeddings = torch.stack(embeddings_stack, dim=-1)
        return seq_xc, seq_xp, seq_y, seq_xc_mark, seq_xp_mark, seq_y_mark, embeddings

    def __len__(self):
        # 长度直接由 sample_end - sample_begin 决定
        return self.sample_end - self.sample_begin

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_MI_P2MFS(Dataset):
    def __init__(self, root_path="/api/wjb/TimeCMA_Vision/dataset/P2MFS_datasets/processed/", flag='train', size=None,
                 features='M', data_path='ECL',
                 target='OT', scale=True, timeenc=0, freq='h',
                 patch_len=16,percent=100,model_name="gpt2"):
        # size [seq_len, label_len, pred_len]
        # info
        self.percent = percent
        self.patch_len = patch_len
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path

        self.data_path = os.path.join(root_path, data_path)
        # self.data_path = os.path.join(root_path, data_path)
        self.data_path = os.path.join(self.data_path, data_path+'-call.csv')

        self.data_path_file = data_path + '_call'

        self.model_name = model_name
        self.embed_path = f"/api/wjb/TimeCMA_Vision/Embeddings/{self.data_path_file}/{flag}/"

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        # 将date列转换为datetime类型（关键：用于日期筛选）
        df_raw['datetime'] = pd.to_datetime(df_raw['datetime'], format='%Y-%m-%d %H:%M:%S')  # 适配你的datetime格式

        # 将date列转换为datetime类型（关键：用于日期筛选）
        df_raw['datetime'] = pd.to_datetime(df_raw['datetime'], format='%Y-%m-%d %H:%M:%S')

        df_raw = df_raw.sort_values('datetime').reset_index(drop=True)

        # -------------------------- 核心修改：按「天数×24小时」动态划分数据集 --------------------------
        # 1. 定义天数参数
        test_len = 14 * 24   # 测试集长度（小时数）
        val_len = 7 * 24     # 验证集长度（小时数）

        total_len = len(df_raw)

        # 3. 计算各数据集的索引边界（左闭右开，适配切片规则）
        # 训练集：0 → 总长度 - 验证集 - 测试集
        train_border1 = 0
        train_border2 = total_len - val_len - test_len

        # 验证集：训练集结束 → 训练集结束 + 验证集长度
        val_border1 = train_border2
        val_border2 = train_border2 + val_len

        # 测试集：验证集结束 → 总长度
        test_border1 = val_border2
        test_border2 = total_len

        # 4. 组装border1s/border2s（保持与原代码结构一致：[train, val, test]）
        border1s = [train_border1, val_border1, test_border1]
        border2s = [train_border2, val_border2, test_border2]

        # 3. 处理训练集的percent参数（如需按比例截取训练集）
        if self.set_type == 0:  # 仅对训练集生效
            original_train_length = border2s[0] - border1s[0]
            new_train_length = original_train_length * self.percent // 100
            border2s[0] = border1s[0] + new_train_length  # 按比例调整训练集结束边界

        # 4. 获取当前划分（train/val/test）的边界
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('datetime')
        df_raw = df_raw[['datetime'] + cols + [self.target]]
        # print(cols)
        
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            # print(self.scaler.mean_)
            # exit()
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['datetime']][border1:border2]
        df_stamp['datetime'] = pd.to_datetime(df_stamp.datetime)
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.datetime.apply(lambda row: row.year)
            df_stamp['month'] = df_stamp.datetime.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.datetime.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.datetime.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.datetime.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.datetime.apply(lambda row: row.minute)
            data_stamp = df_stamp.drop(['datetime'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['datetime'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        # auto_y = self.data_x[s_begin+self.patch_len:s_end+self.patch_len]

        embeddings_stack = []
        # for n in range(self.num_nodes):
        # print("embed_path in __getitem__:", self.embed_path)
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")
                
        embeddings = torch.stack(embeddings_stack, dim=-1)
        # print("Shape of embeddings: " ,embeddings.shape)
        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1
        # h5_files = [f for f in os.listdir(self.embed_path) if f.endswith('.h5')]
        # return len(h5_files)  # 自动匹配实际文件数

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_Traffic_long(Dataset):
    def __init__(self, root_path="/api/wjb/TimeCMA_Vision/dataset/dataset64time/24_TrafficNC_short64/", flag='train', size=None,
                 features='M', data_path='', target='grid_0_0',  # target改为空间变量（如grid_0_0）
                 scale=True, timeenc=0, freq='30min', patch_len=16, percent=100):
        # size [seq_len, label_len, pred_len]：时序窗口长度（需适配64时间步）
        # patch_len=16：对应16个空间变量（grid_0_0~grid_3_3）
        self.percent = percent
        # self.patch_len = patch_len  # 现在对应16个空间变量，非时间步
        if size is None:
            self.seq_len = 16  # 适配你的数据：每个样本固定64个时间步
            self.label_len = 0  # 可自定义，建议和空间变量数/时间步匹配
            self.pred_len = 48   # 可自定义，预测长度
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # 数据集类型映射（train/val/test）
        assert flag in ['train', 'test', 'val']
        self.set_type = flag  # 直接用字符串，无需数字映射
        self.features = features  # M(多变量)/S(单变量)
        self.target = target      # 预测目标：选16个grid中的一个（如grid_0_0）
        self.scale = scale        # 是否归一化
        self.timeenc = timeenc    # 时间特征编码方式：0(原始)/1(时间特征)
        self.freq = freq          # 你的数据是30分钟粒度，改为'30min'

        self.root_path = root_path
        self.data_path = data_path  # 传入CSV的前缀（如'train_data_64N'）

        # 核心修改1：加载对应flag的CSV文件（train/val/test）
        self.csv_file = os.path.join(root_path, f"{self.set_type}_data.csv")
        if not os.path.exists(self.csv_file):
            raise FileNotFoundError(f"CSV文件不存在：{self.csv_file}")

        self.embed_path = f"/api/wjb/TimeCMA_Vision/Embeddings/{self.data_path}/{self.set_type}/"

        self.__read_data__()

    def __read_data__(self):
        # self.scaler = StandardScaler()
        self.scaler = MinMaxScaler(feature_range=(-1, 1))
        df_raw = pd.read_csv(self.csv_file, index_col=None)

        # 步骤1：必须保留sample_id列（核心分组依据）
        if 'sample_id' not in df_raw.columns:
            raise ValueError("CSV文件中缺少sample_id列，请重新生成包含sample_id的CSV！")

        # 步骤2：转换datetime并统一列名
        datetime_col = df_raw.columns[1]  # 第二列是datetime
        df_raw[datetime_col] = pd.to_datetime(df_raw[datetime_col], format='%Y-%m-%d %H:%M:%S')
        df_raw.rename(columns={datetime_col: 'datetime'}, inplace=True)

        # 步骤3：提取16个空间变量
        self.grid_cols = [col for col in df_raw.columns if col.startswith('grid_')]
        if len(self.grid_cols) != 16:
            raise ValueError(f"未找到16个空间变量，仅找到{len(self.grid_cols)}个grid_*列")
        if self.target not in self.grid_cols:
            raise ValueError(f"目标变量{self.target}不在空间变量列表中")

        # 步骤4：全局归一化（按所有数据拟合，保证样本间尺度一致）
        if self.features == 'M' or self.features == 'MS':
            df_data = df_raw[self.grid_cols].copy()
        elif self.features == 'S':
            df_data = df_raw[[self.target]].copy()

         # 步骤5：归一化（仅用训练集拟合scaler，val/test复用）
        if self.scale:
            if self.set_type == 'train':
                # 训练集：拟合并转换
                self.scaler.fit(df_data.values)
                df_data = self.scaler.transform(df_data.values)
            else:
                # 验证/测试集：直接用训练集的scaler转换（需提前保存训练集scaler，这里简化为重新加载训练集拟合）
                # 更优雅的方式：将scaler保存为全局变量/文件，此处为快速适配，重新加载训练集拟合
                train_csv = os.path.join(self.root_path, f"train_data.csv")
                df_train = pd.read_csv(train_csv, index_col=None)
                df_train_data = df_train[self.grid_cols] if self.features == 'M' else df_train[[self.target]]
                self.scaler.fit(df_train_data.values)
                df_data = self.scaler.transform(df_data.values)
        else:
            df_data = df_data.values

        # 步骤5：时间特征编码（全局计算）
        df_stamp = df_raw[['datetime']].copy()
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp['datetime'].dt.year
            df_stamp['month'] = df_stamp['datetime'].dt.month
            df_stamp['day'] = df_stamp['datetime'].dt.day
            df_stamp['weekday'] = df_stamp['datetime'].dt.weekday
            df_stamp['hour'] = df_stamp['datetime'].dt.hour
            df_stamp['minute'] = df_stamp['datetime'].dt.minute
            data_stamp = df_stamp.drop(['datetime'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['datetime'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        # 步骤6：按sample_id分组，筛选出64个时间步的有效样本
        df_raw['data_x'] = list(df_data)  # 每个行的特征数据（list形式）
        df_raw['data_stamp'] = list(data_stamp)  # 每个行的时间特征（list形式）
        sample_groups = df_raw.groupby('sample_id')

        # 遍历每个sample_id的分组，提取完整样本
        valid_samples = []
        for sid, group in sample_groups:
            group = group.reset_index(drop=True)  # 重置索引，避免分组后索引混乱
            # 提取该样本的所有数据
            sample_data_x = np.array(group['data_x'].tolist())  # (64, 16) 或 (64, 1)
            sample_data_y = sample_data_x.copy()  # 标签与特征一致
            sample_data_stamp = np.array(group['data_stamp'].tolist())  # (64, time_feat_dim)
            valid_samples.append({
                'sample_id': sid,
                'data_x': sample_data_x,
                'data_y': sample_data_y,
                'data_stamp': sample_data_stamp
            })

        # 步骤7：按percent截取训练集样本（仅对训练集生效）
        if self.set_type == 'train' and self.percent < 100:
            sample_num = len(valid_samples)
            new_sample_num = int(sample_num * self.percent / 100)
            valid_samples = valid_samples[:new_sample_num]
            print(f"训练集按{self.percent}%截取，保留{new_sample_num}个样本")

        # 存储分组后的有效样本
        self.sample_groups = valid_samples
        print(f"{self.set_type}集加载完成，有效样本数：{len(self.sample_groups)}")

    def __getitem__(self, index):
        # 核心：index是样本的索引，取出该样本的完整数据（64个时间步）
        sample = self.sample_groups[index]
        data_x = sample['data_x']  # (64, feat_dim)
        data_y = sample['data_y']  # (64, feat_dim)
        data_stamp = sample['data_stamp']  # (64, time_feat_dim)

        # 样本内的时序窗口截取（避免跨样本）
        # 确保窗口不越界：seq_len + pred_len ≤ 64
        if self.seq_len + self.pred_len > 64:
            raise ValueError(f"seq_len({self.seq_len}) + pred_len({self.pred_len}) > 64，超出样本的时间步数量！")

        # 固定从样本的起始位置截取（也可随机截取，若需要数据增强）
        s_begin = 0
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        # 截取序列
        seq_x = data_x[s_begin:s_end]  # (seq_len, feat_dim)
        seq_y = data_y[r_begin:r_end]  # (pred_len, feat_dim)
        seq_x_mark = data_stamp[s_begin:s_end]  # (seq_len, time_feat_dim)
        seq_y_mark = data_stamp[r_begin:r_end]  # (pred_len, time_feat_dim)

        embeddings_stack = []
        # for n in range(self.num_nodes):
        # print("embed_path in __getitem__:", self.embed_path)
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")
        
        embeddings = torch.stack(embeddings_stack, dim=-1)

        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings

    def __len__(self):
        # 有效样本数：总长度 - 输入序列长度 - 预测长度
        return len(self.sample_groups)

    def inverse_transform(self, data):
        # 反归一化：恢复原始数值
        return self.scaler.inverse_transform(data)

class Dataset_MI_TN(Dataset):
    def __init__(self, root_path="/api/wjb/TimeCMA_Vision/dataset/processed/Milan/", flag='train', size=None,
                 features='M', data_path='ECL',
                 target='OT', scale=True, timeenc=0, freq='h',
                 patch_len=16,percent=100,model_name="gpt2"):
        # size [seq_len, label_len, pred_len]
        # info
        self.percent = percent
        self.patch_len = patch_len
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path

        if not data_path.endswith('.csv'):
            data_path_file = data_path
            data_path += '.csv' 
        self.data_path = os.path.join(root_path, data_path)
        self.data_path_file = data_path_file

        self.model_name = model_name
        self.embed_path = f"/api/wjb/TimeCMA_Vision/Embeddings/{data_path_file}/{flag}/"

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        # 将date列转换为datetime类型（关键：用于日期筛选）
        df_raw['datetime'] = pd.to_datetime(df_raw['datetime'], format='%Y-%m-%d %H:%M:%S')  # 适配你的datetime格式

        # -------------------------- 核心修改：按日期范围划分数据集 --------------------------
        # 1. 定义各数据集的起止日期（精确到秒，确保覆盖完整时间点）
        date_ranges = {
            'train': (pd.to_datetime('2013-11-01 00:00:00'), pd.to_datetime('2013-12-18 23:59:59')),
            'val': (pd.to_datetime('2013-12-19 00:00:00'), pd.to_datetime('2013-12-25 23:59:59')),
            'test': (pd.to_datetime('2013-12-26 00:00:00'), pd.to_datetime('2014-01-01 23:59:59'))
        }

        # 2. 根据日期范围筛选各数据集的索引
        border1s = []
        border2s = []
        for flag in ['train', 'val', 'test']:
            start, end = date_ranges[flag]
            # 筛选该日期范围内的行索引
            mask = (df_raw['datetime'] >= start) & (df_raw['datetime'] <= end)
            indices = df_raw[mask].index
            if len(indices) == 0:
                raise ValueError(f"{flag}集在日期范围{start}至{end}内无数据，请检查数据或日期格式！")
            border1s.append(indices[0])  # 起始索引（包含）
            border2s.append(indices[-1] + 1)  # 结束索引（不包含，因切片是左闭右开）

        # 3. 处理训练集的percent参数（如需按比例截取训练集）
        if self.set_type == 0:  # 仅对训练集生效
            original_train_length = border2s[0] - border1s[0]
            new_train_length = original_train_length * self.percent // 100
            border2s[0] = border1s[0] + new_train_length  # 按比例调整训练集结束边界

        # 4. 获取当前划分（train/val/test）的边界
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('datetime')
        df_raw = df_raw[['datetime'] + cols + [self.target]]
        # print(cols)
        
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            # print(self.scaler.mean_)
            # exit()
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['datetime']][border1:border2]
        df_stamp['datetime'] = pd.to_datetime(df_stamp.datetime)
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.datetime.apply(lambda row: row.year)
            df_stamp['month'] = df_stamp.datetime.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.datetime.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.datetime.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.datetime.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.datetime.apply(lambda row: row.minute)
            data_stamp = df_stamp.drop(['datetime'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['datetime'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        # auto_y = self.data_x[s_begin+self.patch_len:s_end+self.patch_len]

        embeddings_stack = []
        # for n in range(self.num_nodes):
        # print("embed_path in __getitem__:", self.embed_path)
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")
                
        embeddings = torch.stack(embeddings_stack, dim=-1)
        # print("Shape of embeddings: " ,embeddings.shape)
        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings

    def __len__(self):
        # return len(self.data_x) - self.seq_len - self.pred_len + 1
        h5_files = [f for f in os.listdir(self.embed_path) if f.endswith('.h5')]
        return len(h5_files)  # 自动匹配实际文件数

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path="/home/wjb/TimeCMA/data/", flag='train', size=None, 
                 features='M', data_path='ETTh1', num_nodes=7,
                 target='OT', scale=True, inverse=False, timeenc=0, freq='h',
                 model_name="gpt2"):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train':0, 'val':1, 'test':2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.freq = freq
        self.timeenc = timeenc
        self.num_nodes = num_nodes
        self.root_path = root_path
        self.data_path = data_path

        # Append '.csv' if not present
        if not data_path.endswith('.csv'):
            data_path_file = data_path
            data_path += '.csv' 
        self.data_path = os.path.join(root_path, data_path)
        self.data_path_file = data_path_file

        self.model_name = model_name
        self.embed_path = f"/home/wjb/TimeCMA/Embeddings/{data_path_file}/{flag}/"

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12*30*24 - self.seq_len, 12*30*24+4*30*24 - self.seq_len]
        border2s = [12*30*24, 12*30*24+4*30*24, 12*30*24+8*30*24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        if self.features=='M' or self.features=='MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features=='S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
            
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.date.apply(lambda row: row.year)
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        else:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        # print(f"Length of self.data_x: {len(self.data_x)}")
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
    
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end 
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        embeddings_stack = []
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")       
        
        embeddings = torch.stack(embeddings_stack, dim=-1)

        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings
        # return seq_x, seq_y, seq_x_mark, seq_y_mark
    
    def __len__(self):
        return len(self.data_x) - self.seq_len- self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
   
class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path="/home/wjb/TimeCMA/data/", flag='train', size=None, 
                 features='M', data_path='ETTm1', model_name="gpt2",
                 target='OT', scale=True, inverse=False, timeenc=0, freq='t', cols=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train':0, 'val':1, 'test':2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path

        # Append '.csv' if not present
        if not data_path.endswith('.csv'):
            data_path_file = data_path
            data_path += '.csv' 
        self.data_path = os.path.join(root_path, data_path)
        self.data_path_file = data_path_file

        self.model_name = model_name
        self.embed_path = f"/home/wjb/TimeCMA/Embeddings/{data_path_file}/{flag}/"

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12*30*24*4 - self.seq_len, 12*30*24*4+4*30*24*4 - self.seq_len]
        border2s = [12*30*24*4, 12*30*24*4+4*30*24*4, 12*30*24*4+8*30*24*4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        if self.features=='M' or self.features=='MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features=='S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
            
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.date.apply(lambda row: row.year)
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
    
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end 
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        embeddings_stack = []
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")       
        
        embeddings = torch.stack(embeddings_stack, dim=-1)

        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings
    
    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_Custom(Dataset):
    def __init__(self, root_path="/home/wjb/TimeCMA/data/", flag='train', size=None,
                 features='M', data_path='ECL',
                 target='OT', scale=True, timeenc=0, freq='h',
                 patch_len=16,percent=100,model_name="gpt2"):
        # size [seq_len, label_len, pred_len]
        # info
        self.percent = percent
        self.patch_len = patch_len
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path

        if not data_path.endswith('.csv'):
            data_path_file = data_path
            data_path += '_interpolated.csv' 
        self.data_path = os.path.join(root_path, data_path)
        self.data_path_file = data_path_file

        self.model_name = model_name
        self.embed_path = f"/home/wjb/TimeCMA/Embeddings/{data_path_file}/ori/{flag}/"

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        # print(cols)
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        if self.set_type == 0:
            border2 = (border2 - self.seq_len) * self.percent // 100 + self.seq_len
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            # print(self.scaler.mean_)
            # exit()
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['year'] = df_stamp.date.apply(lambda row: row.year)
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        # auto_y = self.data_x[s_begin+self.patch_len:s_end+self.patch_len]

        embeddings_stack = []
        # for n in range(self.num_nodes):
        # print("embed_path in __getitem__:", self.embed_path)
        file_path = os.path.join(self.embed_path, f"{index}.h5")
        if os.path.exists(file_path):
            with h5py.File(file_path, 'r') as hf:
                data = hf['embeddings'][:]
                tensor = torch.from_numpy(data)
                embeddings_stack.append(tensor.squeeze(0))
        else:
            raise FileNotFoundError(f"No embedding file found at {file_path}")
                
        embeddings = torch.stack(embeddings_stack, dim=-1)
        # print("Shape of embeddings: " ,embeddings.shape)
        return seq_x, seq_y, seq_x_mark, seq_y_mark, embeddings

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)