"""Train convex primitive decomposition model on 3D shapes."""

import argparse
from datetime import datetime
import matplotlib.pyplot as plt
import os
import torch
import numpy as np
from torch.optim import Adam
import json
from utils.convex import ConvexPrimitives, weighted_reconstruction_loss, uniqueness_loss, compactness_loss, translation_loss, shape_uniqueness_loss
from utils.defaults import (DOG, MODELS, DATA_DIR, CONVEX_MODELS_DIR,
                            NUM_CONVEXES, PLANES_PER_CONVEX, NUM_ITERATIONS, BATCH_SIZE, LEARNING_RATE, PLOT)

GT_DATA_LOCATION = DATA_DIR
MODEL_SAVE_LOCATION = CONVEX_MODELS_DIR

# Main training function

def train_convex_model(
    points,
    occupancy,
    K=16,
    H=15,
    num_iterations=5000,
    temperature=1.0,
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
    model = ConvexPrimitives(K=K, H=H, temperature=temperature).to(device)

    # Adam Optimizer - used in CvxNet paper
    optimizer = Adam(model.parameters(), lr=lr)

    # Loss tracking
    losses = {"total": [], "reconstruction": [], "uniqueness": [], "compactness": []}
    
    # Prepare balanced sampling indices
    inside_mask = occupancy > 0.5
    inside_indices = torch.where(inside_mask)[0]
    outside_indices = torch.where(~inside_mask)[0]
    
    print(f"Inside points: {len(inside_indices)} ({len(inside_indices)/len(points)*100:.1f}%)")
    print(f"Outside points: {len(outside_indices)} ({len(outside_indices)/len(points)*100:.1f}%)")

    # Training loop
    for iteration in range(num_iterations):
        optimizer.zero_grad()

        # # Sample batch
        # indices = torch.randint(0, len(points), (batch_size,), device=device)
        # batch_points = points[indices]
        # batch_occ = occupancy[indices]
        
        # Balanced sampling: 50% inside, 50% outside
        n_each = batch_size // 2
        inside_batch = inside_indices[torch.randint(0, len(inside_indices), (n_each,), device=device)]
        outside_batch = outside_indices[torch.randint(0, len(outside_indices), (n_each,), device=device)]
        
        batch_indices = torch.cat([inside_batch, outside_batch])
        batch_points = points[batch_indices]
        batch_occ = occupancy[batch_indices]
        
        #print(f"Batch occupancy distribution: {batch_occ.mean().item():.1%} inside out of {batch_size}")

        # Forward pass
        pred_occ = model(batch_points)

        # Compute losses
        loss_recon = weighted_reconstruction_loss(pred_occ, batch_occ)
        loss_unique = uniqueness_loss(model)
        loss_compact = compactness_loss(model)
        loss_shape_unique = shape_uniqueness_loss(model, points)

        # Combined loss (tune these weights)
        # TODO: Choose weights based on experiments
        loss_total = loss_recon + 0.1 * loss_unique + 0.05 * loss_compact + 0.1 * translation_loss(model)

        # Backward pass
        loss_total.backward()
        optimizer.step()

        # Clamp and normalize parameters after each gradient step
        with torch.no_grad():
            # Normalize plane normals to unit length
            norms = torch.norm(model.plane_normals.data, dim=-1, keepdim=True)
            model.plane_normals.data = model.plane_normals.data / (norms + 1e-8)
            
            # Clamp smoothness to positive values
            model.smoothness.data = torch.clamp(model.smoothness.data, min=0.01)
            
            # Clamp translations to keep convexes near the origin
            model.translations.data = torch.clamp(model.translations.data, -2.5, 2.5)

        # Logging
        if iteration % 100 == 0:
            losses["total"].append(loss_total.item())
            losses["reconstruction"].append(loss_recon.item())
            losses["uniqueness"].append(loss_unique.item())
            losses["compactness"].append(loss_compact.item())
            losses["translation"] = translation_loss(model).item()
            losses["shape_uniqueness"] = loss_shape_unique.item()

            print(
                f"Iter {iteration:5d} | Total: {loss_total.item():.4f} | "
                f"Recon: {loss_recon.item():.4f} | Unique: {loss_unique.item():.4f} | "
                f"Compact: {loss_compact.item():.4f} | "
                f"Translation: {translation_loss(model).item():.4f} | "
                #f"Shape Unique: {loss_shape_unique.item():.4f}"
            )
        
        if PLOT and iteration % 1000 == 0 and iteration > 0:
            plt.hist(pred_occ.detach().numpy(), bins=50)
            plt.title("Predicted occupancy distribution")
            plt.xlabel("Occupancy")
            plt.ylabel("Frequency")
            plt.show()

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
    plt.show()

def sample_balanced_batch(points, occupancy, batch_size):
    """
    Unsed function; replaced with inline code in the training loop.
    Sample a balanced batch of points: 50% inside, 50% outside.
    """
    inside_mask = occupancy > 0.5
    outside_mask = ~inside_mask
    
    inside_indices = np.where(inside_mask)[0]
    outside_indices = np.where(outside_mask)[0]
    
    # Sample half from each
    n_each = batch_size // 2
    inside_sample = np.random.choice(inside_indices, n_each, replace=True)
    outside_sample = np.random.choice(outside_indices, n_each, replace=False)
    
    batch_indices = np.concatenate([inside_sample, outside_sample])
    np.random.shuffle(batch_indices)
    
    return points[batch_indices], occupancy[batch_indices]

def main():
    """Main training pipeline"""
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train convex primitive decomposition model')
    parser.add_argument('--object', type=str, default=DOG, 
                        choices=MODELS,
                        help='Object to train on (default: dog)')
    parser.add_argument('--num-convexes', type=int, default=NUM_CONVEXES,
                        help=f'Number of convex primitives (default: {NUM_CONVEXES})')
    parser.add_argument('--num-planes', type=int, default=PLANES_PER_CONVEX,
                        help=f'Number of planes per convex (default: {PLANES_PER_CONVEX})')
    parser.add_argument('--num-iterations', type=int, default=NUM_ITERATIONS,
                        help=f'Number of training iterations (default: {NUM_ITERATIONS})')
    parser.add_argument('--temp', type=float, default=1.0,
                        help=f'Temperature factor to apply to sigmoid')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help=f'Batch size (default: {BATCH_SIZE})')
    parser.add_argument('--learning-rate', type=float, default=LEARNING_RATE,
                        help=f'Learning rate (default: {LEARNING_RATE})')
    parser.add_argument('--save-path', type=str, default=None,
                        help='Custom save path for the model (default: models/<object>_convex_model_<timestamp>.pth)')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'cpu'],
                        help='Device to use (default: auto-detect)')
    parser.add_argument('--plot', action='store_true',
                        help='Plot training losses (default: False)')
    
    args = parser.parse_args()
    
    if args.plot:
        global PLOT
        PLOT = True
    else:
        PLOT = False
    
    # Load data
    filepath = os.path.join(DATA_DIR, args.object, "points_occupancy.npz")

    data = np.load(filepath)
    points = data["points"]
    occupancy = data["occupancy"]

    print(f"Loaded {len(points)} points for object: {args.object}")
    print(f"Inside ratio: {occupancy.mean():.1%}")
    
    #training_points, training_occupancy = sample_balanced_batch(points, occupancy, args.batch_size)

    # Train model
    if args.device:
        device = args.device
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    print(f"\nTraining Configuration:")
    print(f"  Object: {args.object}")
    print(f"  Number of convexes: {args.num_convexes}")
    print(f"  Planes per convex: {args.num_planes}")
    print(f"  Iterations: {args.num_iterations}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print()

    model, losses = train_convex_model(
        points,
        occupancy,
        K=args.num_convexes,
        H=args.num_planes,
        num_iterations=args.num_iterations,
        temperature=args.temp,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        device=device,
    )

    # Evaluate
    metrics = evaluate_model(model, points, occupancy, device=device)
    print("\nFinal Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")

    print(f"Offset min: {model.plane_offsets.min().item():.4f}")
    print(f"Offset max: {model.plane_offsets.max().item():.4f}")
    print(f"Offset mean: {model.plane_offsets.mean().item():.4f}")
    print(f"Offset std: {model.plane_offsets.std().item():.4f}")

    print(f"Translation range: [{model.translations.min().item():.2f}, {model.translations.max().item():.2f}]")
    print(f"Translation mean: {model.translations.mean(dim=0)}")

    # Run plot_losses function if needed
    if PLOT:
        plot_losses(losses)

    # Save model
    if args.save_path:
        # Use custom save path
        filepath = args.save_path
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    else:
        # Use default save path with timestamp
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(os.path.join(CONVEX_MODELS_DIR, args.object), exist_ok=True)
        filepath = os.path.join(CONVEX_MODELS_DIR, args.object, f"{args.num_convexes}_{args.num_planes}_{args.num_iterations}.pth")

    torch.save(model.state_dict(), filepath)
    print(f"\nModel saved to {filepath}")
    
    if '.pth' not in filepath:
        filepath += '.pth'
    # Save metrics and losses to JSON
    metrics_filepath = filepath.replace('.pth', '_metrics.json')
    
    # Prepare data to save
    training_info = {
        'training_config': {
            'object': args.object,
            'num_convexes': args.num_convexes,
            'planes_per_convex': args.num_planes,
            'num_iterations': args.num_iterations,
            'batch_size': args.batch_size,
            'learning_rate': args.learning_rate,
            'device': device,
        },
        'final_metrics': metrics,
        'training_losses': {
            'total': losses['total'],
            'reconstruction': losses['reconstruction'],
            'uniqueness': losses['uniqueness'],
            'compactness': losses['compactness'],
        },
        'model_statistics': {
            'offset_min': model.plane_offsets.min().item(),
            'offset_max': model.plane_offsets.max().item(),
            'offset_mean': model.plane_offsets.mean().item(),
            'offset_std': model.plane_offsets.std().item(),
            'translation_min': model.translations.min().item(),
            'translation_max': model.translations.max().item(),
            'translation_mean': model.translations.mean(dim=0).tolist(),
        },
        'timestamp': datetime.now().isoformat(),
    }
    
    with open(metrics_filepath, 'w') as f:
        json.dump(training_info, f, indent=2)
    
    print(f"Metrics and losses saved to {metrics_filepath}")


if __name__ == "__main__":
    main()
