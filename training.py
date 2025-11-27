#!/usr/bin/env python
# coding: utf-8

# `training.ipynb`
# Training the network to output a convex representation.


import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.optim import Adam

DOG = "dog"
HAND = "hand"
POT = "pot"
ROD = "rod"
SOFA = "sofa"

GT_DATA_LOCATION = "preprocessed_data"
MODEL_SAVE_LOCATION = "models"

# Settings and Tweakable Parameters

# TODO: Adjust these based on experiments

NUM_CONVEXES = 16  # Number of convex primitives
PLANES_PER_CONVEX = 15  # Number of half-space planes per convex
NUM_ITERATIONS = 5000  # Training iterations
BATCH_SIZE = 8192  # Points per batch
LEARNING_RATE = 1e-3  # Adam optimizer learning rate


PLOT = False  # Whether to plot training curves


# Define the Convex Model Network
class ConvexPrimitives(nn.Module):
    """Learnable convex decomposition using half-space constraints"""

    def __init__(self, K=16, H=15):
        """
        Args:
            K: Number of convex primitives
            H: Number of planes per convex
        """
        super().__init__()
        self.K = K
        self.H = H

        # Learnable parameters

        # Translations for each convex primitive
        self.translations = nn.Parameter(torch.randn(K, 3) * 0.5)  # [K, 3]

        # Smoothness parameters for softmax approximation, initialized to 0.1
        self.smoothness = nn.Parameter(torch.ones(K, 1) * 0.1)  # [K, 1]

        # Plane normals and offsets for half-space constraints
        self.plane_normals = nn.Parameter(torch.randn(K, H, 3))  # [K, H, 3]

        # Plane offsets (d in n·x + d = 0)
        self.plane_offsets = nn.Parameter(torch.randn(K, H) * 0.5)  # [K, H]

    def forward(self, query_points):
        """
        Compute occupancy at query points

        Args:
            query_points: [N, 3] tensor of 3D points

        Returns:
            occupancy: [N] tensor of occupancy values in [0, 1]
        """
        # N = query_points.shape[0] # number of query points
        # K = number of convexes
        # H = number of planes per convex

        # Normalize plane normals to unit length
        normals = F.normalize(self.plane_normals, dim=-1)  # [K, H, 3]

        # Compute signed distance for each point to each plane
        # query_points: [N, 3]
        # normals: [K, H, 3]
        # Result: [N, K, H]
        points_expanded = query_points.unsqueeze(1).unsqueeze(2)  # [N, 1, 1, 3]
        normals_expanded = normals.unsqueeze(0)  # [1, K, H, 3]
        offsets_expanded = self.plane_offsets.unsqueeze(0)  # [1, K, H]

        # Signed distance: n · x + d
        signed_distances = (points_expanded * normals_expanded).sum(
            dim=-1
        ) + offsets_expanded  # [N, K, H]

        # LogSumExp to approximate max (smooth version)
        # For each convex, find the "most violated" constraint
        smoothness_expanded = self.smoothness.unsqueeze(0)  # [1, K, 1]
        smoothness_for_lse = smoothness_expanded.expand(1, self.K, self.H)  # [1, K, H]

        phi = torch.logsumexp(
            signed_distances / (smoothness_for_lse + 1e-6), dim=-1
        )  # [N, K]
        phi = phi * smoothness_expanded.squeeze(-1)  # [N, K]

        # Convert to occupancy with sigmoid
        # phi < 0 means inside (all constraints satisfied)
        # output of 1 means inside, 0 means outside
        convex_occupancy = torch.sigmoid(-phi)  # [N, K]

        # Union of all convexes: 1 - ∏(1 - C_k)
        # Equivalent to: 1 - product of "outside" probabilities
        # Add small epsilon for numerical stability
        union_occupancy = 1 - torch.prod(1 - convex_occupancy + 1e-8, dim=-1)  # [N]

        return union_occupancy


# Loss functions


def weighted_reconstruction_loss(pred_occ, gt_occ):
    """
    Weighted MSE loss to handle class imbalance

    Args:
        pred_occ: [N] predicted occupancy
        gt_occ: [N] ground truth occupancy
    """
    # Count inside/outside
    n_inside = gt_occ.sum()
    n_outside = len(gt_occ) - n_inside
    n_total = len(gt_occ)

    # Compute weights (inverse frequency)
    weight_inside = n_outside / n_total
    weight_outside = n_inside / n_total

    # Apply weights
    weights = torch.where(gt_occ > 0.5, weight_inside, weight_outside)

    # Weighted MSE
    loss = weights * (pred_occ - gt_occ) ** 2
    return loss.mean()


def uniqueness_loss(model):
    """
    Encourage convexes to be distinct (prevent redundancy)
    Penalize overlapping translations
    """
    translations = model.translations  # [K, 3]

    # Pairwise distances between convex centers
    dists = torch.cdist(translations, translations)  # [K, K]

    # Penalize small distances (excluding diagonal)
    mask = 1 - torch.eye(model.K, device=translations.device)
    penalty = torch.exp(-dists) * mask

    return penalty.mean()


def compactness_loss(model):
    """
    Encourage convexes to be compact (not unnecessarily large)
    Penalize large offsets
    """
    return (model.plane_offsets**2).mean()


# Main training function


def train_convex_model(
    points,
    occupancy,
    K=16,
    H=15,
    num_iterations=5000,
    batch_size=8192,
    lr=1e-3,
    device="cpu",
):
    """
    Train convex model on a single shape

    Args:
        points: [N, 3] numpy array of 3D points
        occupancy: [N] numpy array of occupancy labels (0 or 1)
        K: Number of convex primitives
        H: Number of planes per convex
        num_iterations: Training iterations
        batch_size: Points per batch
        lr: Learning rate
        device: 'cuda' or 'cpu'

    Returns:
        model: Trained ConvexPrimitives model
        losses: Dictionary of loss curves
    """
    # Convert to torch tensors
    points = torch.tensor(points, dtype=torch.float32, device=device)
    occupancy = torch.tensor(occupancy, dtype=torch.float32, device=device)

    # Initialize model
    model = ConvexPrimitives(K=K, H=H).to(device)

    # Adam Optimizer - used in CvxNet paper
    optimizer = Adam(model.parameters(), lr=lr)

    # Loss tracking
    losses = {"total": [], "reconstruction": [], "uniqueness": [], "compactness": []}

    # Training loop
    for iteration in range(num_iterations):
        optimizer.zero_grad()

        # Sample batch
        indices = torch.randint(0, len(points), (batch_size,), device=device)
        batch_points = points[indices]
        batch_occ = occupancy[indices]

        # Forward pass
        pred_occ = model(batch_points)

        # Compute losses
        loss_recon = weighted_reconstruction_loss(pred_occ, batch_occ)
        loss_unique = uniqueness_loss(model)
        loss_compact = compactness_loss(model)

        # Combined loss (tune these weights)
        # TODO: Choose weights based on experiments
        loss_total = loss_recon + 0.01 * loss_unique + 0.001 * loss_compact

        # Backward pass
        loss_total.backward()
        optimizer.step()

        # Clamp smoothness to positive values
        with torch.no_grad():
            model.smoothness.data = torch.clamp(model.smoothness.data, min=0.01)

        # Logging
        if iteration % 100 == 0:
            losses["total"].append(loss_total.item())
            losses["reconstruction"].append(loss_recon.item())
            losses["uniqueness"].append(loss_unique.item())
            losses["compactness"].append(loss_compact.item())

            print(
                f"Iter {iteration:5d} | Total: {loss_total.item():.4f} | "
                f"Recon: {loss_recon.item():.4f} | Unique: {loss_unique.item():.4f} | "
                f"Compact: {loss_compact.item():.4f}"
            )

    return model, losses


# Evaluate the trained model on an object
def evaluate_model(model, points, occupancy, device="cuda"):
    """
    Evaluate model on points + occupancy of an object

    Returns:
        metrics: Dictionary with accuracy, IoU, etc.
    """
    points = torch.tensor(points, dtype=torch.float32, device=device)
    occupancy = torch.tensor(occupancy, dtype=torch.float32, device=device)

    model.eval()
    with torch.no_grad():
        # Process in batches to avoid OOM
        batch_size = 16384
        all_preds = []

        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            preds = model(batch)
            all_preds.append(preds)

        pred_occ = torch.cat(all_preds)

        # Threshold predictions
        pred_binary = (pred_occ > 0.5).float()

        # Metrics
        accuracy = (pred_binary == occupancy).float().mean().item()

        # IoU
        intersection = (pred_binary * occupancy).sum().item()
        union = (pred_binary + occupancy).clamp(0, 1).sum().item()
        iou = intersection / (union + 1e-8)

        # Precision / Recall
        true_pos = (pred_binary * occupancy).sum().item()
        pred_pos = pred_binary.sum().item()
        actual_pos = occupancy.sum().item()

        precision = true_pos / (pred_pos + 1e-8)
        recall = true_pos / (actual_pos + 1e-8)

    model.train()

    return {"accuracy": accuracy, "iou": iou, "precision": precision, "recall": recall}

# Visualize SDF points and occupancy
def plot_losses(losses):
    """Plot training curves"""
    _, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(losses["total"])
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Iteration (x100)")

    axes[0, 1].plot(losses["reconstruction"])
    axes[0, 1].set_title("Reconstruction Loss")
    axes[0, 1].set_xlabel("Iteration (x100)")

    axes[1, 0].plot(losses["uniqueness"])
    axes[1, 0].set_title("Uniqueness Loss")
    axes[1, 0].set_xlabel("Iteration (x100)")

    axes[1, 1].plot(losses["compactness"])
    axes[1, 1].set_title("Compactness Loss")
    axes[1, 1].set_xlabel("Iteration (x100)")

    plt.tight_layout()
    plt.savefig("training_curves.png")
    plt.close()


def main():
    """Main training pipeline"""
    
    # Load data
    filepath = os.path.join(GT_DATA_LOCATION, f"{DOG}_points_occupancy.npz")

    data = np.load(filepath)
    points = data["points"]
    occupancy = data["occupancy"]

    print(f"Loaded {len(points)} points")
    print(f"Inside ratio: {occupancy.mean():.1%}")

    # Train model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model, losses = train_convex_model(
        points,
        occupancy,
        K=NUM_CONVEXES,  # Number of convexes
        H=PLANES_PER_CONVEX,  # Planes per convex
        num_iterations=NUM_ITERATIONS,
        batch_size=BATCH_SIZE,
        lr=LEARNING_RATE,
        device=device,
    )

    # Evaluate
    metrics = evaluate_model(model, points, occupancy, device=device)
    print("\nFinal Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    # Run plot_losses function if needed
    if PLOT:
        plot_losses(losses)

    # Save model
    os.makedirs(
        MODEL_SAVE_LOCATION, exist_ok=True
    )  # create export folder if it doesn't exist
    filepath = os.path.join(MODEL_SAVE_LOCATION, f"{DOG}_convex_model.pth")

    torch.save(model.state_dict(), filepath)
    print("\nModel saved to convex_model.pth")


if __name__ == "__main__":
    main()
