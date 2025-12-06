"""
Visualize and compare predicted occupancy vs ground truth for trained models.
Displays side-by-side 3D point clouds to show model predictions.
"""

import torch
import numpy as np
import os
import argparse
import trimesh
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.convex import ConvexPrimitives
from utils.spherenet import SphereNet, bsmin
from utils.defaults import (DOG, HAND, POT, ROD, SOFA,
                            ORIGNAL_MODELS_DIR, DATA_DIR, CONVEX_MODELS_DIR, SPHERENET_MODELS_DIR)


class SphereNetWrapper(torch.nn.Module):
    """Wrapper for SphereNet that handles surface points during evaluation."""
    
    def __init__(self, spherenet_model, surface_points):
        super().__init__()
        self.spherenet = spherenet_model
        self.surface_points = surface_points
        
    def forward(self, query_points):
        """Forward pass that provides surface points to SphereNet."""
        surface_batch = self.surface_points.unsqueeze(0).transpose(2, 1)
        sphere_sdf, _ = self.spherenet(surface_batch, query_points)
        sphere_sdf = bsmin(sphere_sdf, dim=-1)
        return sphere_sdf


def predict_occupancy(model, points, device='cpu', batch_size=10000, model_type='convex'):
    """
    Predict occupancy for points using a trained model.
    
    Args:
        model: Trained model (ConvexNet or SphereNet)
        points: [N, 3] array of query points
        device: 'cuda' or 'cpu'
        batch_size: Number of points to process at once
        model_type: 'convex' or 'sphere'
    
    Returns:
        predicted_occupancy: [N] binary array
        predicted_values: [N] raw prediction values
    """
    model.eval()
    points_torch = torch.tensor(points, dtype=torch.float32, device=device)
    
    all_predictions = []
    
    with torch.no_grad():
        for i in range(0, len(points), batch_size):
            batch = points_torch[i:i+batch_size]
            
            if model_type == 'convex':
                # ConvexNet outputs occupancy directly
                pred = model(batch)
            else:  # sphere
                # SphereNet outputs SDF (negative = inside)
                pred = model(batch)
                pred = (pred < 0).float()  # Convert SDF to occupancy
            
            all_predictions.append(pred.cpu())
    
    predicted_values = torch.cat(all_predictions).numpy()
    predicted_occupancy = (predicted_values > 0.5).astype(float)
    
    return predicted_occupancy, predicted_values


def visualize_comparison(points, gt_occupancy, pred_occupancy, title="Model Comparison", max_points=50000):
    """
    Create interactive 3D visualization comparing ground truth and predictions.
    
    Args:
        points: [N, 3] array of 3D points
        gt_occupancy: [N] ground truth occupancy (0 or 1)
        pred_occupancy: [N] predicted occupancy (0 or 1)
        title: Plot title
        max_points: Maximum points to display (for performance)
    """
    N = len(points)
    
    # Subsample if too many points
    if N > max_points:
        indices = np.random.choice(N, max_points, replace=False)
        points = points[indices]
        gt_occupancy = gt_occupancy[indices]
        pred_occupancy = pred_occupancy[indices]
        N = max_points
    
    # Compute accuracy
    correct = (gt_occupancy == pred_occupancy).astype(float)
    accuracy = correct.mean()
    
    # Separate points by category
    # Ground Truth
    gt_inside = points[gt_occupancy > 0.5]
    gt_outside = points[gt_occupancy <= 0.5]
    
    # Predictions
    pred_inside = points[pred_occupancy > 0.5]
    pred_outside = points[pred_occupancy <= 0.5]
    
    # Correctness
    correct_mask = correct > 0.5
    incorrect_mask = ~correct_mask
    correct_pts = points[correct_mask]
    incorrect_pts = points[incorrect_mask]
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            f'Ground Truth ({len(gt_inside)} inside, {len(gt_outside)} outside)',
            f'Predictions ({len(pred_inside)} inside, {len(pred_outside)} outside)',
            f'Errors (Accuracy: {accuracy:.2%})'
        ),
        specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}, {'type': 'scatter3d'}]]
    )
    
    # Ground Truth visualization
    if len(gt_inside) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=gt_inside[:, 0], y=gt_inside[:, 1], z=gt_inside[:, 2],
                mode='markers',
                marker=dict(size=2, color='blue', opacity=0.7),
                name='GT Inside'
            ),
            row=1, col=1
        )
    
    if len(gt_outside) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=gt_outside[:, 0], y=gt_outside[:, 1], z=gt_outside[:, 2],
                mode='markers',
                marker=dict(size=1, color='red', opacity=0.1),
                name='GT Outside'
            ),
            row=1, col=1
        )
    
    # Predictions visualization
    if len(pred_inside) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=pred_inside[:, 0], y=pred_inside[:, 1], z=pred_inside[:, 2],
                mode='markers',
                marker=dict(size=2, color='blue', opacity=0.7),
                name='Pred Inside'
            ),
            row=1, col=2
        )
    
    if len(pred_outside) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=pred_outside[:, 0], y=pred_outside[:, 1], z=pred_outside[:, 2],
                mode='markers',
                marker=dict(size=1, color='red', opacity=0.1),
                name='Pred Outside'
            ),
            row=1, col=2
        )
    
    # Error visualization
    if len(correct_pts) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=correct_pts[:, 0], y=correct_pts[:, 1], z=correct_pts[:, 2],
                mode='markers',
                marker=dict(size=1, color='green', opacity=0.4),
                name='Correct'
            ),
            row=1, col=3
        )
    
    if len(incorrect_pts) > 0:
        fig.add_trace(
            go.Scatter3d(
                x=incorrect_pts[:, 0], y=incorrect_pts[:, 1], z=incorrect_pts[:, 2],
                mode='markers',
                marker=dict(size=1, color='orange', opacity=0.8),
                name='Incorrect'
            ),
            row=1, col=3
        )
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>Blue=Inside, Red=Outside, Green=Correct, Orange=Error</sub>",
            x=0.5,
            xanchor='center'
        ),
        height=600,
        showlegend=True,
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        scene2=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        scene3=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        )
    )
    
    fig.show()


def main():
    parser = argparse.ArgumentParser(description='Visualize model predictions vs ground truth')
    
    parser.add_argument('--object', type=str, default=DOG,
                        choices=[DOG, HAND, POT, ROD, SOFA],
                        help='Object to visualize (default: dog)')
    parser.add_argument('--model-type', type=str, default='convex',
                        choices=['convex', 'sphere', 'both'],
                        help='Model type to visualize (default: convex)')
    
    # ConvexNet parameters
    parser.add_argument('--num-convexes', type=int, default=16,
                        help='Number of convex primitives (default: 16)')
    parser.add_argument('--num-planes', type=int, default=15,
                        help='Number of planes per convex (default: 15)')
    parser.add_argument('--convex-epochs', type=int, default=2500,
                        help='Number of epochs for convex model (default: 2500)')
    
    # SphereNet parameters
    parser.add_argument('--num-spheres', type=int, default=256,
                        help='Number of sphere primitives (default: 256)')
    parser.add_argument('--sphere-epochs', type=int, default=256,
                        help='Number of epochs for sphere model (default: 256)')
    
    # Visualization parameters
    parser.add_argument('--max-points', type=int, default=50000,
                        help='Maximum points to display (default: 50000)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cuda', 'cpu'],
                        help='Device to use (default: cpu)')
    
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print(f"Visualizing predictions for: {args.object.upper()}")
    print(f"{'='*70}\n")
    
    # Load ground truth data
    data_location = os.path.join(DATA_DIR, args.object, "points_occupancy.npz")
    data = np.load(data_location)
    points = data['points']
    gt_occupancy = data['occupancy']
    
    print(f"Loaded {len(points)} points")
    print(f"Ground truth inside ratio: {gt_occupancy.mean():.2%}\n")
    
    # Visualize ConvexNet
    if args.model_type in ['convex', 'both']:
        print("--- Loading ConvexNet Model ---")
        convex_model_name = f"{args.num_convexes}_{args.num_planes}_{args.convex_epochs}.pth"
        convex_model_path = os.path.join(CONVEX_MODELS_DIR, args.object, convex_model_name)
        
        if not os.path.exists(convex_model_path):
            print(f"ERROR: ConvexNet model not found at {convex_model_path}")
        else:
            convex_model = ConvexPrimitives(K=args.num_convexes, H=args.num_planes)
            convex_model.load_state_dict(torch.load(convex_model_path))
            convex_model = convex_model.to(args.device)
            convex_model.eval()
            
            print("Generating predictions...")
            convex_pred, _ = predict_occupancy(convex_model, points, args.device, model_type='convex')
            
            accuracy = (convex_pred == gt_occupancy).mean()
            print(f"ConvexNet Accuracy: {accuracy:.2%}")
            print(f"Predicted inside ratio: {convex_pred.mean():.2%}\n")
            
            print("Creating visualization...")
            visualize_comparison(
                points, gt_occupancy, convex_pred,
                title=f"ConvexNet - {args.object.upper()} ({args.num_convexes} convexes, {args.num_planes} planes)",
                max_points=args.max_points
            )
    
    # Visualize SphereNet
    if args.model_type in ['sphere', 'both']:
        print("--- Loading SphereNet Model ---")
        
        # Load surface points
        surface_points_path = os.path.join(ORIGNAL_MODELS_DIR, args.object, 'surface_points.ply')
        pcd_model = trimesh.load(surface_points_path)
        surface_points = torch.from_numpy(pcd_model.vertices).float().to(args.device)
        
        sphere_model_name = f"{args.num_spheres}_{args.sphere_epochs}_model.pth"
        sphere_model_path = os.path.join(SPHERENET_MODELS_DIR, args.object, sphere_model_name)
        
        if not os.path.exists(sphere_model_path):
            print(f"ERROR: SphereNet model not found at {sphere_model_path}")
        else:
            sphere_model = SphereNet(num_spheres=args.num_spheres)
            sphere_model.load_state_dict(torch.load(sphere_model_path)['model_state_dict'])
            sphere_model = sphere_model.to(args.device)
            sphere_model.eval()
            
            # Wrap with surface points
            wrapped_model = SphereNetWrapper(sphere_model, surface_points)
            wrapped_model.eval()
            
            print("Generating predictions...")
            sphere_pred, _ = predict_occupancy(wrapped_model, points, args.device, model_type='sphere')
            
            accuracy = (sphere_pred == gt_occupancy).mean()
            print(f"SphereNet Accuracy: {accuracy:.2%}")
            print(f"Predicted inside ratio: {sphere_pred.mean():.2%}\n")
            
            print("Creating visualization...")
            visualize_comparison(
                points, gt_occupancy, sphere_pred,
                title=f"SphereNet - {args.object.upper()} ({args.num_spheres} spheres)",
                max_points=args.max_points
            )
    
    print(f"\n{'='*70}")
    print("Visualization complete!")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
