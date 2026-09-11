# NTANS

Official implementation of **NTANS (Neural Time Attention Network with Sequences for Recommendation)**.

NTANS is a time-aware recommendation framework that jointly models users' sequential interaction behaviors, rating information, and temporal signals. The model combines sequence modeling with attention-based representations to capture both long-term user preferences and time-dependent changes in user interests.

## Overview

The repository contains the implementation and experimental scripts for NTANS and several component variants. The main model integrates:

- user-item interaction representations;
- sequential preference modeling with LSTM;
- temporal attention over historical interactions;
- rating-aware attention;
- item-item collaborative information;
- negative sampling for implicit-feedback recommendation.

The implementation is based on **PyTorch**.

## Repository Structure

```text
TSNAN-main/
├── main_rate_timestamp.py              # Main entry for the full NTANS model
├── main_seq_timestamp.py               # Sequence + temporal-attention experiment
├── main_debug.py                       # Auxiliary/debug experiment script
├── main_debug_new.py                   # Auxiliary/debug experiment script
│
├── model.py                             # Full NTANS model and training engine
├── tsnan.py                             # TSNAN/NTANS model variant
├── model_timestamp_attention.py         # Temporal-attention component
├── model_timestamp_rating_attention.py  # Temporal + rating attention component
├── model_add_attention.py               # Attention-based model variant
├── model_add_attention2.py              # Attention-based model variant
├── model_add_attention3.py              # Attention-based model variant
│
├── lstm_attention.py                    # LSTM with attention
├── lstm_attention_rating.py             # LSTM with rating attention
├── lstm_mlp.py                          # LSTM-MLP module
├── lstm_mlp2.py                         # LSTM-MLP variant
├── mlp.py                               # MLP component
│
├── data_rate_timestamp_attention.py     # Data loader for rating/time attention
├── data_sequence_for_attention.py       # Data loader for sequence/time attention
├── data_lstm.py                         # LSTM data processing
├── data_onlylstm.py                     # Sequence-only data processing
├── metrics.py                           # HR, NDCG and MRR evaluation
├── parsers.py                           # Hyperparameter configuration
│
├── ratings.dat                          # MovieLens-format interaction data
├── yelp.csv                             # Yelp interaction data
├── ciao.csv                             # Ciao interaction data
├── ciao_timestamp.csv                   # Processed Ciao sequential data
└── Amazon/
    ├── user_item.dat
    ├── amazon_timestamp.csv
    ├── item_brand.dat
    ├── item_category.dat
    └── item_view.dat
```

## Requirements

The code requires Python and a CUDA-enabled PyTorch environment.

Recommended packages:

```text
Python >= 3.8
PyTorch
NumPy
pandas
SciPy
```

Install the main dependencies with:

```bash
pip install torch numpy pandas scipy
```

> The current implementation calls `.cuda()` directly in several modules. A CUDA-capable GPU is therefore recommended when reproducing the original experiments.

## Datasets

The repository contains scripts for experiments on multiple recommendation datasets, including:

- MovieLens;
- Yelp;
- Ciao;
- Amazon.

The full NTANS example in `main_rate_timestamp.py` is currently configured for the **Ciao** dataset:

```python
df = pd.read_csv('./ciao.csv',
                 names=['uid', 'mid', 'genreID', 'rating', 'helpfulness', 'timestamp'])

s = pd.read_csv('./ciao_timestamp.csv')
```

To use another dataset, modify the corresponding data-loading lines in the training script.

### Processed Sequential Data

The sequential input used by NTANS contains historical item, rating, and timestamp sequences. Typical processed fields include:

```text
userId
itemId
rating
timestamp
pseq    # historical item sequence
rseq    # historical rating sequence
tseq    # historical timestamp sequence
```

The default sequence length is controlled by `--yj_num` and is set to `10` in `parsers.py`.

## Running NTANS

The recommended entry point for the full model is:

```bash
python main_rate_timestamp.py
```

For the sequence + temporal-attention variant, run:

```bash
python main_seq_timestamp.py
```

Example with customized hyperparameters:

```bash
python main_rate_timestamp.py \
  --num_epoch 100 \
  --batch_size 64 \
  --num_neg 4 \
  --lr 1e-5 \
  --yj_num 10 \
  --gpuid 0
```

## Main Hyperparameters

The main hyperparameters are defined in `parsers.py`.

| Argument | Default | Description |
|---|---:|---|
| `--num_epoch` | 100 | Number of training epochs |
| `--batch_size` | 64 | Training batch size |
| `--num_neg` | 4 | Number of negative samples per positive interaction |
| `--lr` | 1e-5 | Learning rate |
| `--n_emb` | 16 | Latent embedding dimension |
| `--hidden_size` | 64 | LSTM hidden dimension |
| `--emb_lstm` | 64 | LSTM embedding dimension |
| `--num_lstm_layers` | 1 | Number of LSTM layers |
| `--max_len` | 50 | Maximum sequence length |
| `--yj_num` | 10 | Number of historical interactions used by the model |
| `--emb_user` | 64 | User embedding dimension |
| `--emb_item` | 64 | Item embedding dimension |
| `--dropout` | 0.0 | Dropout ratio |
| `--top_k` | 10 | Top-K used for evaluation |
| `--gpuid` | 0 | GPU device ID |
| `--load` | 0 | Whether to resume from a saved checkpoint |
| `--pre_epoch` | -1 | Epoch index of a previously saved checkpoint |

## Evaluation

The evaluation follows a leave-one-out protocol. For each user, one positive interaction is evaluated against sampled negative items.

The implementation reports ranking metrics including:

- **Hit Ratio (HR)**;
- **Normalized Discounted Cumulative Gain (NDCG)**;
- **Mean Reciprocal Rank (MRR)**.

For the full NTANS model, the current evaluation code reports results at several cutoffs, including:

```text
HR@5,   NDCG@5,   MRR@5
HR@10,  NDCG@10,  MRR@10
HR@20,  NDCG@20,  MRR@20
```

## Checkpoints and Pretraining

The full model in `model.py` uses pretrained sequence and temporal modules before joint training.

Before running the full NTANS model, create the checkpoint directories:

```bash
mkdir lstm_ckpts
mkdir nsvd_ckpts
mkdir lstmadd_ckpts
```

The current source code expects pretrained checkpoints under `lstm_ckpts/` and `nsvd_ckpts/`. The exact checkpoint names are defined in `model.py`.

For example:

```text
lstm_ckpts/
nsvd_ckpts/
lstmadd_ckpts/
```

Joint-model checkpoints produced during training are saved to `lstmadd_ckpts/`.

> If pretrained checkpoints are not available, either train the corresponding component models first or modify `load_pretrain_weights()` in `model.py` according to your experimental setup.

## Important Note on Training Files

`data_rate_timestamp_attention.py` currently reads a pre-generated negative-sampling file:

```python
pd.read_csv('./ccc_timestamp.csv')
```

This file is experiment-specific and is not included in the current repository snapshot. Before directly running the original training pipeline, please either:

1. generate the corresponding training file using your preprocessing pipeline; or
2. modify `instance_a_train_loader()` in `data_rate_timestamp_attention.py` to perform negative sampling dynamically.

The same principle applies when switching between MovieLens, Yelp, Ciao, and Amazon experiments: check the active dataset paths in the corresponding `main_*.py` and data-processing files.

## Reproducibility Notes

The current codebase preserves the research implementation used during model development. Some scripts therefore contain commented dataset switches and experiment-specific checkpoint names.

For reproducible experiments, we recommend checking the following before training:

1. activate the intended dataset-loading lines;
2. verify that user and item IDs are mapped consistently;
3. prepare the processed `pseq`, `rseq`, and `tseq` sequences;
4. check the value of `--yj_num` against the processed sequence length;
5. verify the checkpoint names in the model files;
6. ensure that CUDA and the selected `--gpuid` are available.

## Citation

If you find this repository useful for your research, please cite the corresponding NTANS paper:

```bibtex
@article{sun2025neural,
  title={Neural time attention network with sequences for recommendation},
  author={Sun, Haoran and Xiong, Fei},
  journal={Neurocomputing},
  pages={132005},
  year={2025},
  publisher={Elsevier}
}
```

## License

Please refer to the repository license for usage and redistribution terms. If no license file is provided, please contact the authors before redistributing the code.

## Contact

For questions regarding the implementation or experiments, please open an issue in this repository.
