# DGTE: Depth-Aware Geometry Learning for Self-Supervised Taxonomy Expansion

Official codebase for **DGTE** (*Depth-Aware Geometry Learning for Self-Supervised Taxonomy Expansion*), a unified self-supervised taxonomy expansion framework that learns hierarchy-aware cone geometries and relative parent–child depth ordering in both quantum and hyperbolic spaces.

| Variant | Paper Alias | Folder | Core Idea |
|---|---|---|---|
| **DGTE-Quantum** | `DGTE-Q` | `src_quantum/` | Density-matrix quantum fidelity (`F(ρ_p, ρ_q)^λ`) paired with a learned depth-ordering head in Hilbert space |
| **DGTE-Hyperbolic** | `DGTE-H` | `src_hyperbolic/` | Learnable curved cone geometry on the Poincaré ball combining hyperbolic proximity, curvature-aware directional consistency, cone containment, and depth ordering |

Both variants share the same BERT encoder (`bert-base-uncased`), multi-parent InfoNCE contrastive objective with 50/50 hard and random negative sampling, 80:10:10 leaf-node dataset splits, and evaluation metrics.

---

## Table of Contents

1. [Setup](#setup)
2. [Benchmark Datasets & Data Preparation](#benchmark-datasets--data-preparation)
3. [Output Files](#output-files)
4. [Parameter Reference](#parameter-reference)
5. [DGTE-Quantum — Commands per Dataset](#dgte-quantum--commands-per-dataset)
6. [DGTE-Hyperbolic — Commands per Dataset](#dgte-hyperbolic--commands-per-dataset)
7. [Resuming Training from a Checkpoint](#resuming-training-from-a-checkpoint)
8. [How Inference Works](#how-inference-works)
9. [Testing on Different Seeds](#testing-on-different-seeds)

---

## Setup

```bash
pip install torch transformers networkx
```

Place your data under `src_quantum/data/` and `src_hyperbolic/data/` respectively (both models share the same dataset format).

**BERT backbone:** `bert_model` defaults to the relative path `models/bert-base-uncased` (resolved from the repository root, i.e. `<repo_root>/models/bert-base-uncased`). Before running, download and save `bert-base-uncased` there from the repository root (or pass `--bert_model bert-base-uncased`):

```bash
python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('bert-base-uncased').save_pretrained('models/bert-base-uncased'); AutoModel.from_pretrained('bert-base-uncased').save_pretrained('models/bert-base-uncased')"
```

**Run all commands from inside the model folder:**

```bash
cd src_quantum/
# or
cd src_hyperbolic/
```

---

## Benchmark Datasets & Data Preparation

DGTE is evaluated on five benchmark taxonomies using an 80:10:10 strict leaf-node split (80% seed taxonomy, 10% validation leaves, 10% test leaves):

| CLI `--dataset` | Paper Benchmark | Nodes (`\|N\|`) | Edges (`\|E\|`) | Depth (`\|D\|`) |
|---|---|---|---|---|
| `environment` | SemEval-Env | 261 | 261 | 6 |
| `science` | SemEval-Sci | 429 | 452 | 8 |
| `mesh` | MeSH | 9,710 | 10,498 | 10 |
| `psychology` | MAG-PSY-WIKI | 10,671 | 14,080 | 6 |
| `wordnet` | WordNet (114 sub-taxonomies, avg.) | 20.5 | 19.5 | 3 |

Before training on a dataset for the first time, generate the train/val/test splits:

```bash
python dataset_split.py --dataset <name> --force
```

Replace `<name>` with one of: `science`, `environment`, `psychology`, `mesh`, `wordnet`.

This creates split files under `data/<name>/` used by the training loop.

---

## Output Files

### Training

| File | Location | Description |
|---|---|---|
| `<dataset>_best.pt` | `<log_dir>/` | Best checkpoint by Val MRR |
| `<dataset>_best_r1.pt` | `<log_dir>/` | Best checkpoint by Val R@1 |
| `<dataset>_run.jsonl` | `<log_dir>/` | Per-epoch metrics log (MR, MRR, R@1/5/10, Hit@k, P@k; plus WuP@1 in `src_quantum`) |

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
| `--dataset` | Dataset name: `science`, `environment`, `psychology`, `mesh`, `wordnet` |
| `--device` | `cuda` or `cpu` |
| `--epochs` | Total training epochs |
| `--batch_size` | Mini-batch size (number of edges per step before accumulation) |
| `--accum_steps` | Gradient accumulation steps. Effective batch = `batch_size × accum_steps` |
| `--n_negatives` | Balanced 50/50 hard and random negatives sampled per positive edge in InfoNCE loss |
| `--bert_unfreeze_layers` | Number of BERT transformer layers to fine-tune (0 = fully frozen) |
| `--bert_lr` | Learning rate for unfrozen BERT layers (typically 10× smaller than head LR) |
| `--lr` | Learning rate for projection heads and geometry parameters |
| `--eval_every` | Evaluate on validation set every N epochs |
| `--patience` | Early stopping: stop after N epochs without Val MRR or R@1 improvement |
| `--log_dir` | Directory where checkpoints and metric logs are saved |
| `--load` | *(Training only)* Path to an existing `.pt` checkpoint to resume from |
| `--ckpt` | *(Inference only)* Path to the `.pt` checkpoint to load for inference |

### DGTE-Quantum specific (`src_quantum/`)

| Parameter | Description |
|---|---|
| `--state_dim` | Hilbert space dimension `d`. Density matrix is `d×d` |
| `--state_rank` | Low-rank factor `r` for `ρ = LLᵀ / tr(LLᵀ)` |
| `--fidelity_power` | Fidelity exponent `λ` in `S(p,q) = F(ρ_p, ρ_q)^λ + η·tanh(s_q − s_p)` |
| `--eta` | Weight of the hierarchical depth-ordering term `tanh(s_q − s_p)` |
| `--lambda_pur` | Purity-ordering term weight (configured in `QuantumConfig` / CLI) |
| `--temperature` | InfoNCE softmax temperature `τ` |

### DGTE-Hyperbolic specific (`src_hyperbolic/`)

| Parameter | Description |
|---|---|
| `--hyp_dim` | Dimensionality of the Poincaré ball embedding space |
| `--init_curvature` | Initial curvature `c` of the hyperbolic space (learned during training) |
| `--alpha` | Weight of the hyperbolic distance (proximity) term `-α·d_B(p, q)` |
| `--beta` | Weight of the curvature-aware directional alignment term `+β·max(0, r(p, q))³` |
| `--gamma` | Weight of the cone containment penalty `-γ·φ(p, q)²` |
| `--eta` | Weight of the hierarchical depth-ordering term `+η·tanh(s_q − s_p)` |
| `--warmup_epochs` | Epochs before auxiliary geometry losses are activated. Set to `9999` to train with pure InfoNCE |

---

## DGTE-Quantum — Commands per Dataset

> Run all commands from inside `src_quantum/`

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

## DGTE-Hyperbolic — Commands per Dataset

> Run all commands from inside `src_hyperbolic/`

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
# DGTE-Quantum — resume mesh training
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

# DGTE-Hyperbolic — resume wordnet training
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
6. **Metrics printed**: MR, MRR, R@1/5/10, Hit@k (`Hit@1` = Accuracy in the paper), P@k, and `WuP@1` (Wu & Palmer similarity, in `src_quantum`) for both val and test splits.

---

## Testing on Different Seeds

Dataset splits are controlled by `SPLIT_SEED` in `dataset_split.py` (located at `src_quantum/dataset_split.py` and `src_hyperbolic/dataset_split.py`), which sets `random.seed(SPLIT_SEED)` before shuffling leaf candidates for the 80:10:10 train/val/test partition.

To evaluate a dataset on a different split seed (e.g., `10`, `42`, `70`):

1. **Update `SPLIT_SEED`** in `dataset_split.py` inside the corresponding model folder (`src_quantum/dataset_split.py` or `src_hyperbolic/dataset_split.py`):
   ```python
   SPLIT_SEED = 42  # e.g., 10, 42, 70
   ```

2. **Regenerate the split files** using `--force` (otherwise existing split files are skipped):
   ```bash
   python dataset_split.py --dataset <name> --force
   # or regenerate all datasets at once:
   python dataset_split.py --dataset all --force
   ```

3. **Train using a seed-specific `--log_dir`** so checkpoints and logs from different seeds do not overwrite each other:
   ```bash
   # Example (DGTE-Quantum on science, seed 42)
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
     --log_dir logs/quantum_cone/science_seed42
   ```

4. **Run inference (or error analysis)** against that seed's checkpoint:
   ```bash
   python main_infer.py \
     --dataset science \
     --device cuda \
     --state_dim 32 \
     --state_rank 8 \
     --bert_unfreeze_layers 6 \
     --ckpt logs/quantum_cone/science_seed42/science_best.pt \
     --log_dir logs/quantum_cone/science_seed42

   # Or with detailed error analysis:
   python main_infer_error_analysis.py \
     --dataset science \
     --device cuda \
     --state_dim 32 \
     --state_rank 8 \
     --bert_unfreeze_layers 6 \
     --ckpt logs/quantum_cone/science_seed42/science_best.pt \
     --log_dir logs/quantum_cone/science_seed42
   ```

> **Note:** Training negative-sampling randomness is separately seeded via `rng = random.Random(42)` in `src_quantum/trainer.py` and `src_hyperbolic/trainer.py`. Update that value as well if you also want to vary negative-sampling order across runs.
