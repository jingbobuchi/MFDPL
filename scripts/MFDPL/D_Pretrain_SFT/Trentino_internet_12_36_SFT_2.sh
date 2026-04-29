#!/bin/bash
export PYTHONPATH=/path/to/project_root:$PYTHONPATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

data_path="trentino_internet_ST_12_36_SFT_2"
seq_len=12
root_path="/home/wjb/dataset/ST_Vision_LLM_datasets/Trentino_internet/"
train_percent=2
pretrained_path="/home/wjb/MFDPL/checkpoints/trentino_call_ST_12_36_PreTrain_best_model/best_model.pth"


log_path="/home/wjb/MFDPL/logs/ST_Vision_LLM/${data_path}/"
mkdir -p $log_path
for pred_len in 36
do
  for learning_rate in 1e-4 0.0005 0.001 0.005 0.01
#    0.0005 0.001 0.005 0.01
  do
    for batch_size in 2 1
    # 16 32 64
    do
      for e_layer in 1
      do
        for d_layer in 2
        do
          for dropout_n in 0.1 0.3
        #    0.3
          do
            for channel in 512 256 128 64 32
            #  32 64 128 256 512 
            do
              for d_ff in 512 256 128 64 32
            #    32 64 128 256 512
              do
                # 1. 定义当前参数对应的 Log 文件名变量，方便复用
                current_log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_df${d_ff}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"

                # 2. 检查逻辑：
                # [ -f file ] 判断文件是否存在
                # grep -q "pattern" file 判断文件中是否包含指定字符串 (-q 表示静默模式，只返回状态码)
                # 只有当【文件存在】且【包含 "Total time spent:"】时，才跳过
                if [ -f "$current_log_file" ] && grep -q "Total time spent:" "$current_log_file"; then
                    echo ">> [跳过] 任务已完成: ${current_log_file}"
                    continue
                fi

                echo ">> [开始] 运行任务: ${current_log_file}"

                python train_ST_Vision_LLM_SFT.py \
                --is_training 1 \
                --root_path $root_path \
                --data_path $data_path \
                --batch_size $batch_size \
                --num_nodes 100 \
                --seq_len $seq_len \
                --pred_len $pred_len \
                --epochs 100 \
                --seed 42 \
                --channel $channel \
                --learning_rate $learning_rate \
                --dropout_n $dropout_n \
                --e_layer $e_layer \
                --d_ff $d_ff \
                --target "node_54_54" \
                --d_layer $d_layer \
                --train_percent $train_percent \
                --pretrained_path $pretrained_path \
                >"$current_log_file"
                sleep 1  
              done
            done
          done
        done
      done
    done
  done
done  






# seq_len=96
# batch_size=16

# # pred_len 96
# pred_len=96
# learning_rate=1e-4
# channel=64
# e_layer=2
# d_layer=2
# dropout_n=0.5

# log_path="./Results/${data_path}/"
# mkdir -p $log_path
# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 7 \
#   --seq_len $seq_len \
#   --pred_len 96 \
#   --epochs 100 \
#   --seed 2024 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &

# # pred_len = 192
# pred_len=192
# learning_rate=1e-4
# channel=64
# e_layer=2
# d_layer=2
# dropout_n=0.5

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 7 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 2024 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &

# # pred_len 336
# pred_len=336
# learning_rate=1e-4
# channel=64
# e_layer=2
# d_layer=2
# dropout_n=0.5

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 7 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 2024 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &

# # pred_len 720
# pred_len=720
# learning_rate=1e-4
# channel=64
# e_layer=2
# d_layer=2
# dropout_n=0.7

# log_file="${log_path}i${seq_len}_o${pred_len}_lr${learning_rate}_c${channel}_el${e_layer}_dl${d_layer}_dn${dropout_n}_bs${batch_size}.log"
# nohup python train.py \
#   --data_path $data_path \
#   --batch_size $batch_size \
#   --num_nodes 7 \
#   --seq_len $seq_len \
#   --pred_len $pred_len \
#   --epochs 100 \
#   --seed 2024 \
#   --channel $channel \
#   --learning_rate $learning_rate \
#   --dropout_n $dropout_n \
#   --e_layer $e_layer \
#   --d_layer $d_layer > $log_file &
