# Taxonomy Expansion

Two model implementations for taxonomy expansion:

- **src-quantum** — Quantum Cone model (density-matrix fidelity scoring)
- **src-hyperbolic** — Hyperbolic Curved Cone model (Poincaré ball + angular cone)

## Usage

### Training
```bash
python main.py --dataset mesh --epochs 50 --device cuda
# Resume from checkpoint
python main.py --dataset mesh --epochs 20 --load logs/mesh_best.pt --device cuda
```

### Inference
```bash
python main_infer.py --dataset mesh --ckpt logs/mesh_best.pt --device cuda
```
