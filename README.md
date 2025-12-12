# CMPT 464 Final Project - Group 4: Neural Convex Decomposition for 3D Shapes

A neural network approach for representing 3D shapes as unions of convex primitives, compared against a sphere-based baseline.

---

## Overview

This project implements and compares two neural implicit approaches for 3D shape representation:

| Method | Description | Representation |
|--------|-------------|----------------|
| **ConvexNet** (Ours) | Represents shapes as unions of convex primitives defined by half-space planes | K convexes × H planes |
| **SphereNet** (Baseline) | Represents shapes as unions of sphere primitives | K spheres (center + radius) |

Both models learn to predict **occupancy values** (inside=1, outside=0) for arbitrary 3D query points, enabling shape reconstruction and evaluation.

### Supported 3D Objects
`dog`, `hand`, `pot`, `rod`, `sofa` | `bunny`, `chair`, `statue`

---

## Quick Start

### 1. Installation

> Python 3.11 was used for this project

```bash
# Clone the repository
git clone https://github.com/Blzinite/CMPT464_GP.git
cd CMPT464_GP

# Create and activate virtual environment (recommended)
python3 -m venv env
source env/bin/activate  # On Windows: env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Preprocess Data

```bash
# Convert mesh files to point cloud + occupancy format
python loader.py
```

### 3. Train Models - see options below

```bash
# Train ConvexNet on a single shape
python train_convex.py --object dog

# Train SphereNet baseline on a single shape
python train_baseline.py --object dog

# Train ConvexNet on all shapes
python train_all_convex.py

# Train SphereNet on all shapes
python train_all_baseline.py
```

### 4. Evaluate & Compare

```bash
# Evaluate both models on all shapes, using the best models from the ablation study
python evaluate_all_shapes.py

# Visualize predictions vs ground truth
python visualize_predictions.py --object dog
```

### 5. Extract Meshes - see options below

```bash
# Extract mesh from trained ConvexNet model
python extract_mesh.py --object dog
```

---

## Project Structure

```
CMPT464_GP/
│
├── Core Scripts
│   ├── loader.py                  # Data loading & preprocessing
│   ├── train_convex.py            # Train ConvexNet (single shape)
│   ├── train_all_convex.py        # Train ConvexNet (all shapes)
│   ├── train_baseline.py          # Train SphereNet (single shape)
│   ├── train_all_baseline.py      # Train SphereNet (all shapes)
│   ├── evaluate_all_shapes.py     # Model evaluation & comparison
│   ├── extract_mesh.py            # Extract meshes from trained models
│   ├── visualize_predictions.py   # Visualization tools
│   └── ablation_study.py          # Hyperparameter ablation experiments
│
├── Utils
│   └── utils/
│       ├── convex.py              # ConvexNet model definition
│       ├── spherenet.py           # SphereNet model definition
│       ├── dgcnn.py               # DGCNN encoder (for SphereNet)
│       ├── evaluation_utils.py    # Metrics (IoU, Chamfer, etc.)
│       └── defaults.py            # Default hyperparameters
│
├── Data & Models
│   ├── original_models/           # Raw 3D mesh files (.obj, .ply)
│   ├── preprocessed_data/         # Point clouds + occupancy (.npz)
│   ├── models/                    # Trained ConvexNet models
│   ├── spherenet_models/          # Trained SphereNet models
│   ├── ablation_models/           # Ablation study results
│   └── extracted_meshes/          # Reconstructed mesh files
│
├── Notebooks
│   └── notebooks/
│       ├── loader.ipynb           # Data exploration notebook
│       └── training.ipynb         # Training experiments notebook
│
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## Training Options

### ConvexNet (`train_convex.py`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--object` | `dog` | Shape to train on |
| `--num-convexes` | `16` | Number of convex primitives (K) |
| `--num-planes` | `15` | Planes per convex (H) |
| `--num-iterations` | `2500` | Training iterations |
| `--batch-size` | `8192` | Points per batch |
| `--learning-rate` | `0.003` | Adam optimizer LR |
| `--temp` | `1.0` | Temperature for sharpness |
| `--device` | `cpu` | Device (`cpu` or `cuda`) |

**Example:**
```bash
# High-quality training with more primitives
python train_convex.py --object hand --num-convexes 64 --num-planes 25 \
    --num-iterations 5000 --device cuda
```

Models are saved to  `/models/{object}/`

### SphereNet (`train_baseline.py`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--object` | `dog` | Shape to train on |
| `--num-spheres` | `256` | Number of sphere primitives |
| `--num-epochs` | `256` | Training epochs |
| `--batch-size` | `32` | Batch size |
| `--learning-rate` | `0.0005` | Adam optimizer LR |
| `--device` | `cpu` | Device (`cpu` or `cuda`) |

**Example:**
```bash
python train_baseline.py --object pot --num-spheres 128 --num-epochs 300 --device cuda
```

SphereNet models are saved to  `/spherenet_models/{object}/`

---

## Ablation Study

Run systematic experiments across hyperparameter configurations:

> See more details on generating models and graphs in `ablation_study/README.md`

```bash
# List planned experiments (dry run)
python ablation_study.py --dry-run

# Run all ablation experiments
python ablation_study.py --device cuda --save-model

# Run specific sweep (e.g., convexes sweep)
python ablation_study.py --sweep convexes --device cuda

# Run specific experiment (1/1)
python3 ablation_study.py --object chair --fixed-k 32 --fixed-h 25 --iterations 4000 --temp 1.0

```

Results are saved to `ablation_models/` with per-experiment metrics.

---

## Mesh Extraction & Visualization

### Extract Mesh from Trained Model

```bash
# Extract mesh for a specific model
python extract_mesh.py --object dog --num-convexes 16 --num-planes 15

# Extract mesh for a model loaded by filepath (ex. statue)
python3 extract_mesh.py --object statue --num-convexes 64 --num-planes 25 --num-iterations 4000 --model-path ablation_models/statue/statue_K64_H25_I4000_T1.0_20251211_181258.pth

# Save as OBJ file
python extract_mesh.py --object hand --output extracted_meshes/hand.obj

```

### Visualize Predictions

```bash
# Interactive 3D comparison of predictions vs ground truth
python visualize_predictions.py --object dog --model-type convex
```

---

## File Formats

### Input Data (`original_models/`)
- `voxel_and_sdf.npz`: SDF points and values
- `surface_points.ply`: Surface point cloud

### Preprocessed Data (`preprocessed_data/`)
- `points_occupancy.npz`: Contains `points` [N, 3] and `occupancy` [N]

### Trained Models
- ConvexNet: `models/{shape}/{K}_{H}_{iters}.pth`
- SphereNet: `spherenet_models/{shape}/{spheres}_{epochs}_model.pth`
