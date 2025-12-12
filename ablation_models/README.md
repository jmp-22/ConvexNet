# Ablation Study

Systematic hyperparameter experiments for ConvexNet across 8 shapes.

## Directory Structure

```
ablation_models/
├── ablation_summary.csv              # All experiment results (182 runs)
├── ablation_top_models.csv           # Best model per shape (ranked)
├── ablation_top_models_with_unseen.csv  # Best models including unseen shapes
├── {shape}/                          # Per-shape model checkpoints and metrics
│   ├── {run_name}.pth               # Model weights
│   └── {run_name}_metrics.json      # Training metrics
└── graphs/                          # Visualization plots
```

## Experiments

| Rows | Iterations | Description |
|------|------------|-------------|
| 1-50 | 400 | Quick quality sweep |
| 51-100 | 2000 | Standard training |
| 101-150 | 4000 | Extended training |
| 151-175 | 2000 | Temperature sweep (1.0 - 6.0) |

### Hyperparameter Sweeps

**Quality sweep** (convexes, planes):
- (4, 6), (16, 15), (32, 25), (64, 25), (128, 50)

**Planes sweep** (16 convexes fixed):
- 6, 15, 25, 50 planes

**Convexes sweep** (25 planes fixed):
- 4, 16, 32, 64, 128 convexes

**Temperature sweep** (16 convexes, 15 planes):
- 1.0, 1.25, 1.5, 2.0, 4.0, 6.0

## Scripts

| Script | Purpose |
|--------|---------|
| `ablation.py` | Rank models and select top performers |
| `compare_to_baseline.py` | Compare against SphereNet |
| `create_all_graphs.py` | Generate all visualization plots |
| `plot_*_sweep.py` | Individual sweep visualizations |

## Usage

```bash
# Select best models from ablation results
python ablation_models/ablation.py

# Generate comparison plots
python ablation_models/create_all_graphs.py
```

## Metrics

Models are ranked by weighted combination of:
- IoU (2x weight)
- Chamfer distance improvement (2x weight)
- Total/reconstruction/uniqueness/compactness losses