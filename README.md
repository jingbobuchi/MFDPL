<div align="center">
  <h2><b>MFDPL: Multi-domain Feature Disentanglement Prompt Learning for Network Traffic Prediction</b></h2>
</div>

MFDPL is a network traffic prediction framework that disentangles raw traffic signals into multiple domains, introduces prompt-based semantic enhancement with frozen LLMs, and adaptively fuses multimodal representations for accurate spatio-temporal forecasting.

## Paper

- Title: `MFDPL: Multi-domain Feature Disentanglement Prompt Learning for Network Traffic Prediction`
- Project directory: `MFDPL/`
- Paper file: `VLDB_MFDPL.pdf`
- Artifact page: `https://github.com/jingbobuchi/MFDPL`

## Abstract

Spatiotemporal sequence prediction inherently requires modeling multi-domain characteristics and performing multimodal disentanglement to capture complex temporal, spatial, and structural patterns. Network Traffic Prediction (NTP) is a typical spatiotemporal forecasting task, widely deployed in modern network monitoring. Despite significant progress in modeling spatio-temporal dependencies by existing deep learning methods, two primary limitations persist. First, relying on a unified embedding representation struggles to effectively model highly entangled multi-domain features. Second, overlooking the inherent sparsity of raw numerical data hinders the extraction of deep semantic information. To address these constraints, we propose a novel framework, Multi-domain Feature Disentanglement Prompt Learning (MFDPL), for NTP. MFDPL disentangles raw traffic data across multiple domains and introduces prompt learning for semantic enhancement, thereby significantly boosting predictive performance and generalization capabilities. Specifically, we first design a Multimodal Network Traffic Embedding (MNTE) module. This module not only disentangles raw data into temporal, spectral, and geometric features to mitigate mutual interference caused by feature entanglement but also incorporates these disentangled feature descriptions into a unified prompt text. Leveraging Large Language Models (LLMs), it generates multimodal knowledge embeddings, achieving semantic enhancement of multi-domain knowledge. Furthermore, we introduce an Adaptive Multimodal Feature Fusion (AMFF) mechanism. It utilizes a cross-attention module to capture similarities between modality-specific features and their corresponding prompt embeddings, while a sparse Mixture-of-Experts (MoE) routing selectively integrates task-relevant information, realizing precise feature alignment and efficient fusion. Ultimately, a Network Traffic Decoding (NTD) module projects the high-dimensional semantic features into future predictions. Extensive experiments on seven real-world datasets demonstrate the superiority and effectiveness of MFDPL.

## Highlights

- Main model implementation: `models/MFDPL.py`
- Main training entry: `train.py`
- Supervised fine-tuning entry: `train_SFT.py`
- Zero-shot evaluation entry: `train_zero_shot.py`
- Embedding storage pipeline: `storage/store_emb_ST_Vision.py`
- Core framework modules from the paper:
  - `MNTE`: Multimodal Network Traffic Embedding
  - `AMFF`: Adaptive Multimodal Feature Fusion
  - `NTD`: Network Traffic Decoding
- Ablation variants:
  - `train_noTS.py`
  - `train_noFS.py`
  - `train_noVS.py`
  - `train_noEnDn.py`

## Repository Structure

```text
MFDPL/
|-- checkpoints/                # Saved checkpoints
|-- data_provider/              # Dataset loaders
|-- Embeddings/                 # Stored prompt embeddings
|-- layers/                     # Model layers
|-- models/                     # MFDPL and ablation model variants
|-- scripts/MFDPL/              # Shell scripts for experiments
|-- storage/                    # Prompt embedding generation/storage
|-- utils/                      # Metrics and utilities
|-- train.py                    # Main training / evaluation
|-- train_SFT.py                # Fine-tuning from pretrained checkpoints
|-- train_zero_shot.py          # Zero-shot evaluation from pretrained checkpoints
|-- train_noTS.py               # Ablation without TS branch
|-- train_noFS.py               # Ablation without frequency branch
|-- train_noVS.py               # Ablation without visual branch
|-- train_noEnDn.py             # Ablation without encoder-decoder design
|-- env_ubuntu.yaml
|-- env_windows.yaml
|-- VLDB_MFDPL.pdf
```

## Environment

The repository provides Conda environment files:

```bash
conda env create -f env_ubuntu.yaml
```

or

```bash
conda env create -f env_windows.yaml
```

The previous README mentions the following environment:

- Python 3.11
- PyTorch 2.1.2
- CUDA 12.1
- torchvision 0.8.0

## Data Preparation

The code expects dataset roots to be passed through `--root_path`, while dataset identifiers are passed through `--data_path`.

Examples of dataset names supported by the current training code include:

- `milan_internet_ST_12_10`
- `milan_internet_ST_12_30`
- `milan_internet_ST_12_36`
- `milan_internet_ST_12_60`
- `milan_sms_ST_12_36`
- `trentino_internet_ST_12_36`
- `trentino_sms_ST_12_36`

Few-shot settings supported in code include:

- `*_few_shot5`
- `*_few_shot10`

Transfer and zero-shot settings supported in code include:

- `trentino_call_ST_12_36_PreTrain`
- `*_SFT_2`
- `*_zero_shot`

The original project also referenced public time-series datasets from TimesNet and TFB. If you are reproducing the full pipeline, place the processed datasets under your local data root and update the shell scripts or command-line arguments accordingly.

## Prompt Embedding Storage

The repository includes a prompt-embedding storage pipeline under `storage/`.

Generate and store embeddings with:

```bash
python storage/store_emb_ST_Vision.py \
  --root_path /path/to/dataset_root \
  --data_path milan_internet_ST \
  --input_len 12 \
  --output_len 36 \
  --divide train
```

Stored embeddings are written to:

```text
./Embeddings/{data_path}_{input_len}_{output_len}/{divide}/
```

## Training

Use `train.py` for the main MFDPL training pipeline.

Example:

```bash
python train.py \
  --is_training 1 \
  --root_path /path/to/dataset_root \
  --data_path trentino_sms_ST_12_36 \
  --num_nodes 100 \
  --seq_len 12 \
  --pred_len 36 \
  --batch_size 16 \
  --learning_rate 0.0005 \
  --channel 256 \
  --d_ff 32 \
  --e_layer 1 \
  --d_layer 2 \
  --dropout_n 0.3 \
  --target node_54_54 \
  --seed 42
```

Important arguments used throughout the codebase:

- `--root_path`: dataset root directory
- `--data_path`: dataset identifier
- `--num_nodes`: number of nodes / spatial entities
- `--seq_len`: input length
- `--pred_len`: prediction horizon
- `--train_percent`: fraction of training data used
- `--channel`, `--d_ff`, `--e_layer`, `--d_layer`, `--dropout_n`: core model hyperparameters

Checkpoints are saved under:

```text
./checkpoints/
```

## Pretraining and Fine-Tuning

Use `train_SFT.py` for supervised fine-tuning from a pretrained checkpoint.

Example:

```bash
python train_SFT.py \
  --is_training 1 \
  --root_path /path/to/dataset_root \
  --data_path trentino_sms_ST_12_36_SFT_2 \
  --num_nodes 100 \
  --seq_len 12 \
  --pred_len 36 \
  --batch_size 8 \
  --learning_rate 0.01 \
  --channel 32 \
  --d_ff 256 \
  --e_layer 1 \
  --d_layer 2 \
  --dropout_n 0.1 \
  --target node_54_54 \
  --train_percent 100 \
  --pretrained_path /path/to/best_model.pth
```

The current code loads only the pretrained parameters whose names and tensor shapes match the target model.

## Zero-Shot Evaluation

Use `train_zero_shot.py` for zero-shot evaluation from a pretrained model path.

Example:

```bash
python train_zero_shot.py \
  --is_training 0 \
  --root_path /path/to/dataset_root \
  --data_path trentino_sms_ST_12_36_zero_shot \
  --num_nodes 100 \
  --seq_len 12 \
  --pred_len 36 \
  --batch_size 8 \
  --learning_rate 0.01 \
  --channel 32 \
  --d_ff 256 \
  --e_layer 1 \
  --d_layer 2 \
  --dropout_n 0.1 \
  --target node_54_54 \
  --pretrained_path /path/to/pretrained_checkpoint_dir_or_file
```

## Ablation Studies

The repository includes several ablation settings.

- `train_noTS.py`: removes the TS branch
- `train_noFS.py`: removes the frequency branch
- `train_noVS.py`: removes the visual branch
- `train_noEnDn.py`: removes the encoder-decoder design

The corresponding shell scripts are grouped under:

- `scripts/MFDPL/wo_ts/`
- `scripts/MFDPL/wo_fs/`
- `scripts/MFDPL/wo_vs/`
- `scripts/MFDPL/wo_EnDn/`
- `scripts/MFDPL/wo_ts_statics/`

## Experiment Scripts

Experiment launch scripts are organized in `scripts/MFDPL/`:

- main experiments: `scripts/MFDPL/*.sh`
- few-shot experiments: `scripts/MFDPL/C_few_shot/`
- pretraining and SFT: `scripts/MFDPL/D_Pretrain_SFT/`
- zero-shot experiments: `scripts/MFDPL/E_Pretrain_zero_shot/`
- ablation experiments: `scripts/MFDPL/wo_*/`

Before running these scripts, check and update local paths such as:

- `root_path`
- `log_path`
- `pretrained_path`
- `CUDA_VISIBLE_DEVICES`
- `PYTHONPATH`

Some shell scripts still reference historical Python entry filenames such as `train_ST_Vision_LLM.py`. In the current repository snapshot, the actual Python entry points present at the project root are:

- `train.py`
- `train_SFT.py`
- `train_zero_shot.py`

If you use the provided shell scripts directly, align them with your local code entry names first.

## Notes

- The storage code currently contains several hard-coded local paths.
- The repository uses absolute paths in multiple shell scripts.
- For portability, it is recommended to replace machine-specific paths before running experiments on a new environment.

## Citation

If you use this repository, please cite the MFDPL paper.

```bibtex
@article{liu2026mfdpl,
  title={MFDPL: Multi-domain Feature Disentanglement Prompt Learning for Network Traffic Prediction},
  author={Liu, Yao and Wang, Jingbo and Hou, Rui and Zhang, Lanyi and Lu, Mengya and Jiang, Ruilin and Xie, Jun and Liu, Qiao},
  journal={Proceedings of the VLDB Endowment},
  note={PVLDB reference information in the current PDF is draft-formatted and the DOI field is not finalized}
}
```

## Contact

Please refer to the paper or repository for contact information if needed.
