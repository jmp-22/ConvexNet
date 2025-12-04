# CMPT 464 Final Project
Generating Neural Convexes

## Overview

This project implements two neural approaches for 3D shape representation:
1. **ConvexNet** - Represents shapes as unions of convex primitives (our approach)
2. **SphereNet** - Represents shapes as unions of sphere primitives (baseline)

Both models learn to predict occupancy/SDF values for 3D shapes and are evaluated on 5 objects: dog, hand, pot, rod, and sofa.

---

## Project Structure

```
.
├── loader.py                   # Data loading and visualization utilities
├── train_convex.py            # Train single ConvexNet model
├── train_all_convex.py        # Train ConvexNet for all shapes
├── train_baseline.py          # Train single SphereNet model
├── train_all_baseline.py      # Train SphereNet for all shapes
├── evaluate_all_shapes.py     # Evaluate and compare both models
├── utils/
│   ├── convex.py             # ConvexNet model definition
│   ├── spherenet.py          # SphereNet model definition
│   ├── dgcnn.py              # DGCNN encoder for SphereNet
│   ├── evaluation_utils.py   # Evaluation metrics and utilities
│   └── defaults.py           # Default hyperparameters
├── original_models/           # Original 3D mesh files
├── preprocessed_data/         # Preprocessed point clouds
├── models/                    # Trained ConvexNet models
└── spherenet_models/          # Trained SphereNet models
```

---

## Module Overview

### 1. **Data Loading Module** (`loader.py`)

**Purpose:** Load, preprocess, and visualize 3D shape data as point clouds with occupancy labels.

**Key Functions:**
- `load_model(object_name)` - Load raw mesh data
- `preprocess_model(object_name)` - Convert mesh to point cloud with occupancy
- `plot_sdf_3d(points, occupancy)` - Visualize 3D point clouds interactively

**Data Format:**
- Input: `.obj` or `.ply` mesh files from `original_models/`
- Output: `.npz` files containing:
  - `points`: [N, 3] array of (x, y, z) coordinates
  - `occupancy`: [N] binary array (1 = inside, 0 = outside)

**Example Usage:**
```bash
python3 loader.py
```

---

### 2. **Training Modules**

#### 2.1 **ConvexNet Training** (`train_convex.py`, `train_all_convex.py`)

**Purpose:** Train neural network to represent shapes as unions of convex primitives.

**Model Architecture:**
- K convex primitives, each defined by H half-spaces (planes)
- Learnable plane normals, offsets, and convex translations
- Smooth minimum operations for differentiable unions/intersections

**Training Features:**
- Balanced sampling (50% inside, 50% outside points)
- Multi-term loss function:
  - Reconstruction loss (primary)
  - Uniqueness loss (prevent duplicate primitives)
  - Compactness loss (encourage tight primitives)
  - Translation loss (regularize primitive positions)

**Single Shape Training:**
```bash
# Train dog with default params: 16 convexes, 15 planes, 2500 iterations
python train_convex.py --object dog --num-convexes 16 --num-planes 15 --num-iterations 2500

# Train with custom parameters
python train_convex.py --object hand --num-convexes 32 --num-planes 25 \
    --num-iterations 5000 --learning-rate 0.001 --device cuda
```

**All Shapes Training:**
```bash
# Train all 5 shapes with default parameters
python train_all_convex.py

# Train all with custom configuration
python train_all_convex.py --num-convexes 32 --num-planes 25 --num-iterations 5000 --device cuda
```

**Output:**
- Model weights: `models/{object}/{K}_{H}_{iterations}.pth`
- Metrics: `models/{object}/{K}_{H}_{iterations}_metrics.json`

#### 2.2 **SphereNet Training** (`train_baseline.py`, `train_all_baseline.py`)

**Purpose:** Train baseline model that represents shapes using sphere primitives.

**Model Architecture:**
- DGCNN encoder extracts features from surface point cloud
- MLP decoder predicts sphere parameters (centers + radii)
- SDF computed as distance to nearest sphere

**Training Features:**
- Surface-aware: uses surface point clouds as input
- Additional regularization losses (optional):
  - Overlap loss (prevent overlapping spheres)
  - Radius regularization (prevent degenerate spheres)
  - Coverage loss (ensure inside points are covered)
  - Surface point loss (align spheres with surface)

**Single Shape Training:**
```bash
# Train dog with 256 spheres, 500 epochs
python train_baseline.py --object dog --num-spheres 256 --num-epochs 500

# Train with additional losses for better quality
python train_baseline.py --object hand --num-spheres 256 --num-epochs 1000 \
    --use-additional-losses --learning-rate 0.0005
```

**All Shapes Training:**
```bash
# Train all 5 shapes with default parameters
python train_all_baseline.py

# Note: Edit train_all_baseline.py to customize parameters:
# - num_spheres (default: 256)
# - num_epochs (default: 256)
# - use_additional_losses (default: True)
```

**Output:**
- Model weights: `spherenet_models/{object}/{num_spheres}_{epochs}_model.pth`
- Sphere parameters: `baseline_output/{object}_sphere_params_{num_spheres}.npy`
- Visualization: `baseline_output/{object}_spheres_{num_spheres}.obj`

---

### 3. **Evaluation Module** (`evaluate_all_shapes.py`)

**Purpose:** Comprehensively evaluate and compare ConvexNet and SphereNet models.

**Evaluation Metrics:**
- **IoU (Intersection over Union)** - Shape overlap accuracy
- **Accuracy** - Percentage of correctly classified points
- **Precision** - Ratio of correct inside predictions
- **Recall** - Ratio of inside points correctly identified

**Key Features:**
- Evaluates both models on all 5 shapes
- Generates comparison table (CSV)
- Saves detailed results (JSON)
- Automatically loads correct models based on parameters

**Basic Evaluation:**
```bash
# Evaluate with default parameters (16 convexes, 15 planes, 256 spheres)
python evaluate_all_shapes.py
```

**Custom Evaluation:**
```bash
# Evaluate specific model configurations
python evaluate_all_shapes.py \
    --num-convexes 32 --num-planes 25 --convex-epochs 5000 \
    --num-spheres 256 --sphere-epochs 500

# Evaluate on GPU
python evaluate_all_shapes.py --device cuda

# Custom output files
python evaluate_all_shapes.py \
    --output-file my_results.json \
    --csv-file my_comparison.csv
```

**Output Files:**
- `evaluation_results.json` - Detailed metrics for all shapes
- `convexnet_vs_spherenet.csv` - Comparison table

**Example Output:**
```
======================================================================
EVALUATING SHAPE: DOG
======================================================================

--- Evaluating ConvexNet (Ours) ---
IoU: 0.87, Accuracy: 0.93, Precision: 0.89, Recall: 0.91

--- Evaluating SphereNet (Baseline) ---
IoU: 0.85, Accuracy: 0.92, Precision: 0.88, Recall: 0.90
```

---

## Quick Start Guide

### Complete Workflow

```bash
# 1. Setup environment
python3 -m venv env
source env/bin/activate  # MacOS/Linux
pip install -r requirements.txt

# 2. Preprocess data (if needed)
python loader.py

# 3. Train ConvexNet models
python train_all_convex.py --num-convexes 16 --num-planes 15 --num-iterations 2500

# 4. Train SphereNet models
python train_all_baseline.py

# 5. Evaluate both models
python evaluate_all_shapes.py

# 6. View results
cat evaluation_results.json
```

### Training Individual Models

```bash
# Quick test on single shape
python train_convex.py --object dog --num-iterations 1000
python train_baseline.py --object dog --num-epochs 200

# Higher-quality training
python train_convex.py --object dog --num-convexes 32 --num-planes 25 --num-iterations 5000
python train_baseline.py --object dog --num-spheres 256 --num-epochs 500 --use-additional-losses
```

---

## Default Hyperparameters

All defaults are defined in `utils/defaults.py`:

**ConvexNet:**
- Number of convexes: 16
- Planes per convex: 15
- Training iterations: 2500
- Batch size: 8192
- Learning rate: 0.001

**SphereNet:**
- Number of spheres: 256
- Training epochs: 256
- Learning rate: 0.0005
- Additional losses: Enabled

---