# Baseline Training and Evaluation Guide

This guide explains how to train and evaluate the SphereNet baseline models for all 5 shapes (dog, hand, pot, rod, sofa).

---

## Overview

The baseline system uses **SphereNet**, a neural network that learns to represent 3D shapes using sphere primitives. The model:
- Takes surface point clouds as input
- Learns to predict sphere parameters (centers and radii)
- Represents shapes using multiple sphere primitives
- Outputs signed distance field (SDF) values for any query point

---

## Training

### Option 1: Train All Shapes at Once (Recommended)

Train all 5 shapes sequentially with a single command:

```bash
python3 train_all_baseline.py
```

**Default Configuration:**
- num_spheres = 256
- num_epochs = 256
- learning_rate = 0.0005
- use_additional_losses = True

**Customization:**
Edit the variables at the top of `train_all_baseline.py`:
```python
num_spheres = 256
num_epochs = 256
learning_rate = 0.0005
use_additional_losses = True
```

### Option 2: Train Individual Shapes

Train a specific shape with custom parameters:

> Important: Run all scripts from project root!

```bash
python3 train_baseline.py --object dog --num-spheres 256 --num-epochs 500
```

**Available Arguments:**
- `--object`: Shape to train (choices: dog, hand, pot, rod, sofa)
- `--num-spheres`: Number of sphere primitives (default: 256)
- `--num-epochs`: Training iterations (default: 500)
- `--learning-rate`: Optimizer learning rate (default: 0.0005)
- `--use-additional-losses`: Enable regularization losses (flag)
- `--overlap-weight`: Weight for overlap loss (default: 0.01)
- `--radius-weight`: Weight for radius regularization (default: 0.01)
- `--coverage-weight`: Weight for coverage loss (default: 0.05)
- `--surface-weight`: Weight for surface point loss (default: 0.01)

**Example with Additional Losses:**
```bash
python3 train_baseline.py --object hand --num-spheres 128 \
    --num-epochs 1000 --use-additional-losses
```

---

## Training Output

Models are saved to `./spherenet_models/<object>` with the following files:

For each shape (e.g., dog with 256 spheres) in `./spherenet_models/dog/`:
- `spherenet_256.pth` - Trained model weights and metadata
- `sphere_params_256.npy` - Final sphere parameters (numpy array)
- `spheres_256.obj` - Visualization of sphere primitives (3D mesh)

---

## Evaluation

Evaluate all trained models against ground truth data:

```bash
python3 evaluate_all_shapes.py
```

**What it does:**
1. Loads each shape's trained SphereNet model from `spherenet_models/{shape}/`
2. Loads ground truth occupancy data from `preprocessed_data/`
3. Computes evaluation metrics for each shape
4. Prints results with IoU, accuracy, precision, and recall

**Output Format:**
Results are stored in a dictionary and printed with `pprint` showing metrics for each shape.

The dictionary is saved as `evaluation_results.json`. 

---

## Additional Losses Explained

The `--use-additional-losses` flag for SphereNet enables four regularization losses to improve shape quality:

1. **Overlap Loss** (weight: 0.01)
   - Discourages spheres from overlapping
   - Promotes diverse sphere placement

2. **Radius Regularization** (weight: 0.01)
   - Prevents degenerate spheres (too small or too large)
   - Keeps radii in range [0.01, 0.4]

3. **Coverage Loss** (weight: 0.05)
   - Ensures inside points are covered by spheres
   - Penalizes gaps in the representation

4. **Surface Point Loss** (weight: 0.01)
   - Encourages spheres to be near surface points
   - Improves surface reconstruction accuracy

---

## Model Architecture

**SphereNet Components:**
1. **DGCNN Encoder** - Extracts features from surface point cloud
2. **MLP Decoder** - Predicts sphere parameters from features
3. **SDF Computation** - Calculates signed distance for query points
4. **Smooth Minimum (bsmin)** - Combines multiple sphere SDFs

**Forward Pass:**
```
surface_points → DGCNN → features → Decoder → sphere_params
query_points + sphere_params → determine_sphere_sdf → SDF values
```

---

## Quick Start

**Complete workflow:**

```bash
# 1. Train all models
python3 train_all_baseline.py

# 2. Evaluate all models (after checking trained models in spherenet_models/)
python3 evaluate_all_shapes.py
```

---

## Tips for Best Results

1. **Use additional losses** for better shape reconstruction.
2. **Train with 256 spheres** for detailed reconstructions - although there's not much of a difference compared to 64 spheres.
3. **Run 500 or less epochs** for reasonable training time (I prefer 256)