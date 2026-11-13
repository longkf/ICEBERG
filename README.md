# ICEBERG

This repository provides the implementation of **ICEBERG** proposed in the paper:

**Inferring Gene Regulatory Networks from Single-Cell RNA-Seq Data via Directed Common Neighbor-Guided Spectral GNN**

## 1. Prepare the Data

Two options are available for preparing the training, validation, and test sets.

### Option 1: Use the Pre-split Data

The `Data` directory contains the pre-generated training, validation, and test sets for each dataset, network type, and candidate-gene setting. You can directly use these files without performing additional data partitioning.

### Option 2: Generate the Data Splits

Alternatively, you can remove the existing `Data` directory and generate the data splits manually using `Train_Test_Split.py`.

Run the following command from the `Code` directory:

```bash
python Train_Test_Split.py --data hESC --net STRING --num 500
```

Replace the arguments as needed:

- `--data`: Cell type (`hESC`, `hHEP`, `mDC`, `mESC`, `mHSC-E`, `mHSC-GM`, or `mHSC-L`).
- `--net`: Network type (`STRING`, `Non-Specific`, `Specific`, or `Lofgof`).
- `--num`: Number of candidate target genes (`500` or `1000`).

Run this command for each required combination of cell type, network type, and candidate-gene setting. Note that the LOF/GOF network is available only for mESC.

## 2. Train ICEBERG

After preparing the data, run `train.py` from the `Code` directory:

```bash
python train.py --cell hESC --net STRING --model_lr 0.01
```

Replace the arguments according to the experimental setting:

- `--cell`: Cell type.
- `--net`: Network type.
- `--model_lr`: Learning rate, set according to the network type:

| Network type | Learning rate |
|---|---:|
| STRING | 0.01 |
| Non-Specific | 0.01 |
| Lofgof (LOF/GOF) | 0.01 |
| Specific | 0.005 |

The default candidate-gene setting is `1000`. To run experiments with 500 candidate target genes, additionally specify `--num 500`.

All other training parameters use their default values defined in `train.py`, including the number of runs, maximum training epochs, hidden and output dimensions, propagation hops, batch size, and early stopping patience.

The trained model checkpoints are saved in the `Save` directory.
