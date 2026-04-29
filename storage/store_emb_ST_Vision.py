import torch
import sys
import os
import time
import h5py
import argparse
from torch.utils.data import DataLoader
from pathlib import Path
# 获取当前脚本（store_emb.py）的绝对路径
current_file = Path(__file__).resolve()
# 定位到 MPL_MOE 目录（storage的上一级目录）
mpl_moe_dir = current_file.parent.parent  # storage的父目录就是MPL_MOE
# 将 MPL_MOE 目录添加到 Python 搜索路径
sys.path.append(str(mpl_moe_dir))
from data_provider.data_loader_save import Dataset_ST_Vision_LLM, Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom
from gen_prompt_emb_ST_Vision import GenPromptEmb

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default='cuda:1', help="")
    parser.add_argument("--root_path", type=str, default="/home/wjb/TimeCMA_Vision/dataset/ST_Vision_LLM_datasets/Milan_internet/")
    parser.add_argument("--data_path", type=str, default="milan_internet_ST_wo_vs")
    parser.add_argument("--num_nodes", type=int, default=7)
    parser.add_argument("--input_len", type=int, default=12)
    parser.add_argument("--output_len", type=int, default=36)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--l_layers", type=int, default=12)
    parser.add_argument("--model_name", type=str, default="gpt2")
    parser.add_argument("--divide", type=str, default="train")
    parser.add_argument("--num_workers", type=int, default=min(10, os.cpu_count()))
    return parser.parse_args()

def get_dataset(data_path, flag, input_len, output_len, root_path):
    datasets = {
        'ETTh1': Dataset_ETT_hour,
        'ETTh2': Dataset_ETT_hour,
        'ETTm1': Dataset_ETT_minute,
        'ETTm2': Dataset_ETT_minute,
        'milan_internet_ST':Dataset_ST_Vision_LLM,
        'milan_sms_ST':Dataset_ST_Vision_LLM,
        'trentino_internet_ST':Dataset_ST_Vision_LLM,
        'trentino_sms_ST':Dataset_ST_Vision_LLM,
        'trentino_call_ST':Dataset_ST_Vision_LLM,

        'milan_internet_ST_wo_ts_statics':Dataset_ST_Vision_LLM,
        'milan_sms_ST_wo_ts_statics':Dataset_ST_Vision_LLM,
        'trentino_internet_ST_wo_ts_statics':Dataset_ST_Vision_LLM,
        'trentino_sms_ST_wo_ts_statics':Dataset_ST_Vision_LLM,

        'milan_internet_ST_wo_ts':Dataset_ST_Vision_LLM,
        'milan_sms_ST_wo_ts':Dataset_ST_Vision_LLM,
        'trentino_internet_ST_wo_ts':Dataset_ST_Vision_LLM,
        'trentino_sms_ST_wo_ts':Dataset_ST_Vision_LLM,

        'milan_internet_ST_wo_fs':Dataset_ST_Vision_LLM,
        'milan_sms_ST_wo_fs':Dataset_ST_Vision_LLM,
        'trentino_internet_ST_wo_fs':Dataset_ST_Vision_LLM,
        'trentino_sms_ST_wo_fs':Dataset_ST_Vision_LLM,

        'milan_internet_ST_wo_vs':Dataset_ST_Vision_LLM,
        'milan_sms_ST_wo_vs':Dataset_ST_Vision_LLM,
        'trentino_internet_ST_wo_vs':Dataset_ST_Vision_LLM,
        'trentino_sms_ST_wo_vs':Dataset_ST_Vision_LLM,

    }
    dataset_class = datasets.get(data_path, Dataset_Custom)
    return dataset_class(flag=flag, size=[input_len, 0, output_len], data_path=data_path, root_path = root_path)

def save_embeddings(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_set = get_dataset(args.data_path, 'train', args.input_len, args.output_len, args.root_path)
    print(args.root_path)
    test_set = get_dataset(args.data_path, 'test', args.input_len, args.output_len, args.root_path)
    val_set = get_dataset(args.data_path, 'val', args.input_len, args.output_len, args.root_path)

    data_loader = {
        'train': DataLoader(train_set, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers),
        'test': DataLoader(test_set, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers),
        'val': DataLoader(val_set, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=args.num_workers)
    }[args.divide]

    gen_prompt_emb = GenPromptEmb(
        device=device, # type: ignore
        input_len=args.input_len,
        data_path=args.data_path,
        model_name=args.model_name,
        d_model=args.d_model,
        layer=args.l_layers,
        divide=args.divide
    ).to(device)

    save_path = f"./Embeddings/{args.data_path}_{args.input_len}_{args.output_len}/{args.divide}/"
    os.makedirs(save_path, exist_ok=True)

    emb_time_path = f"./Results/emb_logs/"
    os.makedirs(emb_time_path, exist_ok=True)

    for i, (x, y, x_mark, y_mark) in enumerate(data_loader):
        embeddings = gen_prompt_emb.generate_embeddings(x.to(device), x_mark.to(device))

        file_path = f"{save_path}{i}.h5"
        with h5py.File(file_path, 'w') as hf:
            hf.create_dataset('embeddings', data = embeddings.cpu().numpy())

        # # Save and visualize the first sample
        # if i >= 0:
        #     break
    
if __name__ == "__main__":
    args = parse_args()
    t1 = time.time()
    save_embeddings(args)
    t2 = time.time()
    print(f"Total time spent: {(t2 - t1)/60:.4f} minutes")