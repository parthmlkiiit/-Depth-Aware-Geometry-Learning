# Taxonomy Expansion — Replication Guide

Two geometry-based models for **taxonomy expansion** (predicting where new terms attach in an existing concept hierarchy):

| Model | Folder | Core idea |
|---|---|---|
| **Quantum Cone** | `src-quantum/` | Density-matrix fidelity scoring in a quantum Hilbert space |
| **Hyperbolic Cone** | `src-hyperbolic/` | Curved cone scoring on the Poincaré ball (hyperbolic geometry) |

Both share the same datasets, data utilities, evaluation metrics, and BERT encoder backbone.

---

## Table of Contents

1. [Setup](#setup)
2. [Data Preparation](#data-preparation)
3. [Output Files](#output-files)
4. [Parameter Reference](#parameter-reference)
5. [Quantum Cone — Commands per Dataset](#quantum-cone--commands-per-dataset)
6. [Hyperbolic Cone — Commands per Dataset](#hyperbolic-cone--commands-per-dataset)
7. [Resuming Training from a Checkpoint](#resuming-training-from-a-checkpoint)

---

## Setup

```bash
pip install torch transformers networkx
```

Place your data under `src-quantum/data/` and `src-hyperbolic/data/` respectively (both models share the same dataset format).

**Run all commands from inside the model folder:**

```bash
cd src-quantum/
# or
cd src-hyperbolic/
```

---

## Data Preparation

Before training on a dataset for the first time, generate the train/val/test splits:

```bash
python dataset_split.py --dataset <name> --force
```

Replace `<name>` with one of: `science`, `environment`, `food`, `psychology`, `mesh`, `wordnet`.

This creates split files under `data/<name>/` used by the training loop.

---

## Output Files

### Training

| File | Location | Description |
|---|---|---|
| `<dataset>_best.pt` | `<log_dir>/` | Best checkpoint by Val MRR |
| `<dataset>_best_r1.pt` | `<log_dir>/` | Best checkpoint by Val R@1 |
| `<dataset>_run.jsonl` | `<log_dir>/` | Per-epoch metrics log (MR, MRR, R@1/5/10, Hit@k, P@k) |

### Inference

| File | Location | Description |
|---|---|---|
| `<dataset>_infer_predictions.jsonl` | `<log_dir>/` | Per-query predictions in `gold : pred1, pred2, ..., pred10` format |

The predictions JSONL contains one JSON object per evaluated split (val + test), with:
```json
{
  "split": "test",
  "n_good": 469,
  "n_ok": 156,
  "n_bad": 191,
  "queries": {
    "stress fibers": "actin cytoskeleton : actin cytoskeleton, nerve fibers, cytoskeleton, ...",
    "electric impedance": "electric conductivity : electric conductivity, electrical equipment, ..."
  }
}
```
Each key is a query term; the value is `"gold_parent(s) : rank1_pred, rank2_pred, ..., rank10_pred"`.

---

## Parameter Reference

### Shared parameters (both models)

| Parameter | Description |
|---|---|
| `--dataset` | Dataset name: `science`, `environment`, `food`, `psychology`, `mesh`, `wordnet` |
| `--device` | `cuda` or `cpu` |
| `--epochs` | Total training epochs |
| `--batch_size` | Mini-batch size (number of edges per step before accumulation) |
| `--accum_steps` | Gradient accumulation steps. Effective batch = `batch_size × accum_steps` |
| `--n_negatives` | Hard negatives sampled per positive edge in InfoNCE loss |
| `--bert_unfreeze_layers` | Number of BERT transformer layers to fine-tune (0 = fully frozen) |
| `--bert_lr` | Learning rate for unfrozen BERT layers (typically 10× smaller than head LR) |
| `--lr` | Learning rate for projection heads and geometry parameters |
| `--eval_every` | Evaluate on validation set every N epochs |
| `--patience` | Early stopping: stop after N epochs without Val MRR or R@1 improvement |
| `--log_dir` | Directory where checkpoints and metric logs are saved |
| `--load` | *(Training only)* Path to an existing `.pt` checkpoint to resume from |
| `--ckpt` | *(Inference only)* Path to the `.pt` checkpoint to load for inference |

### Quantum Cone specific

| Parameter | Description |
|---|---|
| `--state_dim` | Hilbert space dimension `d`. Density matrix is `d×d`. Larger = more expressive but slower |
| `--state_rank` | Low-rank factor `r` for the Cholesky parameterization `ρ = LL†/tr(LL†)`. Controls mixed-state capacity |
| `--fidelity_power` | Exponent applied to quantum fidelity: `score = F(ρ_parent, ρ_child)^p`. Higher = sharper discrimination |
| `--eta` | Weight of the depth-ordering term in the score function |
| `--lambda_pur` | Weight of the purity-ordering term (child should be purer than parent) |
| `--temperature` | InfoNCE softmax temperature τ. Lower = harder contrastive task |

### Hyperbolic Cone specific

| Parameter | Description |
|---|---|
| `--hyp_dim` | Dimensionality of the Poincaré ball embedding space |
| `--init_curvature` | Initial curvature `c` of the hyperbolic space (learned during training) |
| `--alpha` | Weight of the angular cone term in the scoring function |
| `--beta` | Weight of the directional alignment term |
| `--gamma` | Weight of the aperture (cone angle) term |
| `--eta` | Weight of the depth-ordering term |
| `--warmup_epochs` | Epochs before aux losses (cone, depth, boundary) are activated. Set to `9999` to disable aux losses entirely |

---

## Quantum Cone — Commands per Dataset

> Run all commands from inside `src-quantum/`

---

### Dataset — environment

```bash
# Train
python main.py \
  --dataset environment \
  --device cuda \
  --state_dim 32 \
  --state_rank 8 \
  --fidelity_power 3.0 \
  --eta 0.5 \
  --temperature 0.07 \
  --epochs 150 \
  --batch_size 8 \
  --accum_steps 8 \
  --n_negatives 40 \
  --bert_unfreeze_layers 6 \
  --bert_lr 1e-6 \
  --lr 3e-4 \
  --eval_every 2 \
  --patience 20 \
  --log_dir logs/quantum_cone/environment

# Inference
python main_infer.py \
  --dataset environment \
  --device cuda \
  --state_dim 32 \
  --state_rank 8 \
  --bert_unfreeze_layers 6 \
  --ckpt logs/quantum_cone/environment/environment_best.pt \
  --log_dir logs/quantum_cone/environment
```

---

### Dataset — science

```bash
# Train
python main.py \
  --dataset science \
  --device cuda \
  --state_dim 32 \
  --state_rank 8 \
  --fidelity_power 3.0 \
  --eta 0.5 \
  --temperature 0.07 \
  --epochs 150 \
  --batch_size 8 \
  --accum_steps 8 \
  --n_negatives 40 \
  --bert_unfreeze_layers 6 \
  --bert_lr 1e-6 \
  --lr 3e-4 \
  --eval_every 2 \
  --patience 20 \
  --log_dir logs/quantum_cone/science

# Inference
python main_infer.py \
  --dataset science \
  --device cuda \
  --state_dim 32 \
  --state_rank 8 \
  --bert_unfreeze_layers 6 \
  --ckpt logs/quantum_cone/science/science_best.pt \
  --log_dir logs/quantum_cone/science
```


---

### Dataset — psychology

```bash
# Train
python main.py \
  --dataset psychology \
  --device cuda \
  --state_dim 32 \
  --state_rank 8 \
  --fidelity_power 3.0 \
  --eta 0.5 \
  --lambda_pur 0.5 \
  --temperature 0.07 \
  --epochs 100 \
  --batch_size 16 \
  --accum_steps 16 \
  --n_negatives 64 \
  --bert_unfreeze_layers 12 \
  --bert_lr 2e-6 \
  --lr 1e-4 \
  --eval_every 1 \
  --patience 20 \
  --log_dir logs/quantum_cone/psychology

# Inference
python main_infer.py \
  --dataset psychology \
  --device cuda \
  --state_dim 32 \
  --state_rank 8 \
  --fidelity_power 3.0 \
  --eta 0.5 \
  --lambda_pur 0.5 \
  --bert_unfreeze_layers 12 \
  --ckpt logs/quantum_cone/psychology/psychology_best.pt \
  --log_dir logs/quantum_cone/psychology
```

---

### Dataset — mesh

```bash
# Train
python main.py \
  --dataset mesh \
  --device cuda \
  --state_dim 48 \
  --state_rank 12 \
  --fidelity_power 2.5 \
  --eta 0.3 \
  --lambda_pur 0.3 \
  --temperature 0.12 \
  --epochs 50 \
  --batch_size 16 \
  --accum_steps 4 \
  --n_negatives 64 \
  --bert_unfreeze_layers 12 \
  --bert_lr 2e-6 \
  --lr 3e-4 \
  --eval_every 1 \
  --patience 15 \
  --log_dir logs/quantum_cone/mesh

# Inference
python main_infer.py \
  --dataset mesh \
  --device cuda \
  --state_dim 48 \
  --state_rank 12 \
  --fidelity_power 2.5 \
  --eta 0.3 \
  --lambda_pur 0.3 \
  --bert_unfreeze_layers 12 \
  --ckpt logs/quantum_cone/mesh/mesh_best.pt \
  --log_dir logs/quantum_cone/mesh
```

---

### Dataset — wordnet

```bash
# Train
python main.py \
  --dataset wordnet \
  --device cuda \
  --state_dim 32 \
  --state_rank 8 \
  --fidelity_power 3.0 \
  --eta 0.5 \
  --temperature 0.07 \
  --epochs 100 \
  --batch_size 8 \
  --accum_steps 16 \
  --n_negatives 64 \
  --bert_unfreeze_layers 12 \
  --bert_lr 5e-6 \
  --lr 1e-4 \
  --eval_every 2 \
  --patience 15 \
  --log_dir logs/quantum_cone/wordnet

# Inference
python main_infer.py \
  --dataset wordnet \
  --device cuda \
  --state_dim 32 \
  --state_rank 8 \
  --bert_unfreeze_layers 12 \
  --ckpt logs/quantum_cone/wordnet/wordnet_best.pt \
  --log_dir logs/quantum_cone/wordnet
```

---

## Hyperbolic Cone — Commands per Dataset

> Run all commands from inside `src-hyperbolic/`

---

### Dataset — environment

```bash
# Train
python main.py \
  --dataset environment \
  --device cuda \
  --hyp_dim 128 \
  --epochs 150 \
  --batch_size 8 \
  --accum_steps 24 \
  --n_negatives 64 \
  --bert_unfreeze_layers 6 \
  --bert_lr 2e-6 \
  --lr 3e-4 \
  --warmup_epochs 9999 \
  --eval_every 2 \
  --log_dir logs/hyperbolic/environment

# Inference
python main_infer.py \
  --dataset environment \
  --device cuda \
  --hyp_dim 128 \
  --bert_unfreeze_layers 6 \
  --ckpt logs/hyperbolic/environment/environment_best.pt \
  --log_dir logs/hyperbolic/environment
```

---

### Dataset — science

```bash
# Train
python main.py \
  --dataset science \
  --device cuda \
  --hyp_dim 128 \
  --epochs 150 \
  --batch_size 8 \
  --accum_steps 24 \
  --n_negatives 64 \
  --bert_unfreeze_layers 6 \
  --bert_lr 2e-6 \
  --lr 3e-4 \
  --warmup_epochs 9999 \
  --eval_every 2 \
  --log_dir logs/hyperbolic/science

# Inference
python main_infer.py \
  --dataset science \
  --device cuda \
  --hyp_dim 128 \
  --bert_unfreeze_layers 6 \
  --ckpt logs/hyperbolic/science/science_best.pt \
  --log_dir logs/hyperbolic/science
```

---

### Dataset — psychology

```bash
# Train
python main.py \
  --dataset psychology \
  --device cuda \
  --hyp_dim 128 \
  --epochs 100 \
  --batch_size 16 \
  --accum_steps 16 \
  --n_negatives 64 \
  --bert_unfreeze_layers 12 \
  --bert_lr 2e-6 \
  --lr 3e-4 \
  --warmup_epochs 9999 \
  --eval_every 1 \
  --log_dir logs/hyperbolic/psychology

# Inference
python main_infer.py \
  --dataset psychology \
  --device cuda \
  --hyp_dim 128 \
  --bert_unfreeze_layers 6 \
  --ckpt logs/hyperbolic/psychology/psychology_best.pt \
  --log_dir logs/hyperbolic/psychology
```

---

### Dataset — mesh

```bash
# Train
python main.py \
  --dataset mesh \
  --device cuda \
  --hyp_dim 128 \
  --epochs 100 \
  --batch_size 16 \
  --accum_steps 16 \
  --n_negatives 64 \
  --bert_unfreeze_layers 8 \
  --bert_lr 2e-6 \
  --lr 3e-4 \
  --warmup_epochs 9999 \
  --eval_every 1 \
  --log_dir logs/hyperbolic/mesh

# Inference
python main_infer.py \
  --dataset mesh \
  --device cuda \
  --hyp_dim 128 \
  --bert_unfreeze_layers 6 \
  --ckpt logs/hyperbolic/mesh/mesh_best.pt \
  --log_dir logs/hyperbolic/mesh
```

---

### Dataset — wordnet

```bash
# Train
python main.py \
  --dataset wordnet \
  --device cuda \
  --hyp_dim 128 \
  --epochs 100 \
  --batch_size 8 \
  --accum_steps 16 \
  --n_negatives 64 \
  --bert_unfreeze_layers 12 \
  --bert_lr 5e-6 \
  --lr 1e-4 \
  --warmup_epochs 9999 \
  --eval_every 2 \
  --log_dir logs/hyperbolic/wordnet

# Inference
python main_infer.py \
  --dataset wordnet \
  --device cuda \
  --hyp_dim 128 \
  --bert_unfreeze_layers 12 \
  --ckpt logs/hyperbolic/wordnet/wordnet_best.pt \
  --log_dir logs/hyperbolic/wordnet
```

---

## Resuming Training from a Checkpoint

Both models support `--load` to continue training from an existing checkpoint:

```bash
# Quantum Cone — resume mesh training
python main.py \
  --dataset mesh \
  --device cuda \
  --state_dim 48 \
  --state_rank 12 \
  --fidelity_power 2.5 \
  --eta 0.3 \
  --lambda_pur 0.3 \
  --temperature 0.12 \
  --epochs 30 \
  --batch_size 16 \
  --accum_steps 4 \
  --n_negatives 64 \
  --bert_unfreeze_layers 12 \
  --bert_lr 2e-6 \
  --lr 3e-4 \
  --log_dir logs/quantum_cone/mesh_continued \
  --load logs/quantum_cone/mesh/mesh_best.pt

# Hyperbolic — resume wordnet training
python main.py \
  --dataset wordnet \
  --device cuda \
  --hyp_dim 128 \
  --epochs 20 \
  --batch_size 8 \
  --accum_steps 16 \
  --n_negatives 64 \
  --bert_unfreeze_layers 12 \
  --bert_lr 5e-6 \
  --lr 1e-4 \
  --warmup_epochs 9999 \
  --eval_every 2 \
  --log_dir logs/hyperbolic/wordnet_continued \
  --load logs/hyperbolic/wordnet/wordnet_best.pt
```

> **Note:** The `--load` flag loads the model weights only. The optimizer state and scheduler are freshly initialized. Specify `--epochs` as the number of **additional** epochs you wish to train.

---

## How Inference Works

1. The script loads the trained `.pt` checkpoint from `--ckpt`.
2. It encodes all seed (taxonomy) nodes and all query (new term) nodes using the BERT backbone.
3. For every query, it scores every seed node as a candidate parent and ranks them.
4. **Console output**: prints the top good/bad prediction examples to help diagnose model quality.
5. **Saved output**: writes `<dataset>_infer_predictions.jsonl` to `--log_dir`, containing all val and test query predictions in `gold : pred1, ..., pred10` format.
6. **Metrics printed**: MR, MRR, R@1/5/10, Hit@k, P@k for both val and test splits.
