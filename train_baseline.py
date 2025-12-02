"""Task 3: Shape abstraction with neural networks"""
# Part of the code in adopted from DualSDF repository.
import torch
import numpy as np
import torch.nn as nn
import os
import trimesh
import argparse
from dgcnn import DGCNNFeat
from spherenet import *

MODELS_LOCATION = 'original_models'
NUM_SPHERES = 256

def visualise_spheres(sphere_params, reference_model, save_path=None):
    sphere_params = sphere_params.cpu().detach().numpy()
    sphere_centers = sphere_params[..., :3]
    sphere_radii = np.abs(sphere_params[..., 3])
    scene = trimesh.Scene()
    if reference_model is not None:
        scene.add_geometry(reference_model)
    for center, radius in zip(sphere_centers, sphere_radii):
        sphere = trimesh.creation.icosphere(radius=radius, subdivisions=2)
        sphere.apply_translation(center)
        scene.add_geometry(sphere)
    if save_path is not None:
        scene.export(save_path)
    #scene.show()


def visualise_sdf(points, values):
    """Visualise the SDF values as a point cloud."""
    # Use trimesh to create a point cloud from the SDF values
    inside_points = points[values < 0]
    outside_points = points[values > 0]
    inside_points = trimesh.points.PointCloud(inside_points)
    outside_points = trimesh.points.PointCloud(outside_points)
    inside_points.colors = [0, 0, 1, 1]  # Blue color for inside points
    outside_points.colors = [1, 0, 0, 1]  # Red color for outside points
    scene = trimesh.Scene()
    scene.add_geometry([inside_points, outside_points])
    scene.show()

# Get sdf points and sdf_values from 'model'.npz
# Return points and occupancy values
def open_model(model):
    filepath = os.path.join(MODELS_LOCATION, model, 'voxel_and_sdf.npz')
    data = np.load(filepath)
    sdf_points = data['sdf_points']
    sdf_values = data['sdf_values']
    return sdf_points, sdf_values


def sphere_overlap_loss(sphere_params):
    """
    Penalize overlapping spheres to encourage diversity.
    
    Args:
        sphere_params: [K, 4] tensor of sphere parameters (center xyz, radius)
    
    Returns:
        Scalar loss value
    """
    centers = sphere_params[:, :3]  # [K, 3]
    radii = sphere_params[:, 3]      # [K]
    
    # Compute pairwise distances between sphere centers
    # centers: [K, 3] -> [K, 1, 3] - [1, K, 3] -> [K, K, 3]
    dist_vectors = centers.unsqueeze(0) - centers.unsqueeze(1)  # [K, K, 3]
    distances = torch.norm(dist_vectors, dim=-1)  # [K, K]
    
    # Sum of radii for each pair
    radii_sum = radii.unsqueeze(0) + radii.unsqueeze(1)  # [K, K]
    
    # Overlap occurs when distance < sum of radii
    # Penalize overlaps (excluding self-overlap on diagonal)
    overlap = torch.relu(radii_sum - distances)  # [K, K]
    mask = 1 - torch.eye(sphere_params.shape[0], device=sphere_params.device)
    overlap = overlap * mask
    
    return overlap.mean()


def sphere_radius_regularization(sphere_params, min_radius=0.01, max_radius=0.4):
    """
    Regularize sphere radii to prevent degenerate solutions.
    Penalize spheres that are too small or too large.
    
    Args:
        sphere_params: [K, 4] tensor of sphere parameters
        min_radius: Minimum desired radius
        max_radius: Maximum desired radius
    
    Returns:
        Scalar loss value
    """
    radii = sphere_params[:, 3]  # [K]
    
    # Penalize radii outside the desired range
    too_small = torch.relu(min_radius - radii)
    too_large = torch.relu(radii - max_radius)
    
    return (too_small.mean() + too_large.mean())


def sphere_coverage_loss(sphere_params, points, values, threshold=0.0):
    """
    Encourage spheres to cover the inside points of the shape.
    Penalize inside points (negative GT SDF) that are outside all spheres.
    
    Args:
        sphere_params: [K, 4] tensor of sphere parameters
        points: [N, 3] query points
        values: [N] ground truth SDF values
        threshold: SDF threshold for determining inside/outside
    
    Returns:
        Scalar loss value
    """
    # Find ground truth inside points
    inside_mask = values < threshold  # [N]
    inside_points = points[inside_mask]  # [M, 3] where M <= N
    
    if inside_points.shape[0] == 0:
        return torch.tensor(0.0, device=points.device)
    
    # Compute SDF for inside points with respect to all spheres
    sphere_sdf = determine_sphere_sdf(inside_points, sphere_params)  # [M, K]
    
    # Get minimum SDF (closest sphere) for each inside point
    min_sdf = sphere_sdf.min(dim=-1)[0]  # [M]
    
    # Penalize inside points that are outside all spheres (positive SDF)
    uncovered = torch.relu(min_sdf)
    
    return uncovered.mean()


def gradient_loss(sphere_sdf, values, points):
    """
    Penalize incorrect SDF gradients near the surface.
    The gradient of the SDF should have unit norm near the surface.
    
    Args:
        sphere_sdf: [N] predicted SDF values
        values: [N] ground truth SDF values
        points: [N, 3] query points (with requires_grad=True)
    
    Returns:
        Scalar loss value
    """
    if not points.requires_grad:
        # Enable gradient tracking for points
        points = points.detach().requires_grad_(True)
    
    # Compute gradients of predicted SDF with respect to points
    gradients = torch.autograd.grad(
        outputs=sphere_sdf,
        inputs=points,
        grad_outputs=torch.ones_like(sphere_sdf),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]  # [N, 3]
    
    # Gradient magnitude should be close to 1 near the surface
    gradient_norm = torch.norm(gradients, dim=-1)  # [N]
    
    # Weight by proximity to surface (smaller |SDF| = closer to surface)
    surface_weights = torch.exp(-torch.abs(values) * 10)  # [N]
    
    # Penalize deviation from unit norm
    gradient_error = ((gradient_norm - 1.0) ** 2) * surface_weights
    
    return gradient_error.mean()


def surface_point_loss(sphere_params, surface_points):
    """
    Encourage at least some spheres to be near the surface points.
    
    Args:
        sphere_params: [K, 4] sphere parameters
        surface_points: [N, 3] surface point cloud
    
    Returns:
        Scalar loss value
    """
    centers = sphere_params[:, :3]  # [K, 3]
    
    # Compute distance from each sphere center to nearest surface point
    # centers: [K, 1, 3], surface_points: [1, N, 3] -> [K, N, 3]
    dists = torch.norm(
        centers.unsqueeze(1) - surface_points.unsqueeze(0),
        dim=-1
    )  # [K, N]
    
    # Minimum distance from each sphere to any surface point
    min_dists = dists.min(dim=-1)[0]  # [K]
    
    # Encourage spheres to be close to surface
    return min_dists.mean()


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train SphereNet baseline model')
    parser.add_argument('--object', type=str, default='dog',
                        choices=['dog', 'hand', 'pot', 'rod', 'sofa'],
                        help='Object to train on (default: dog)')
    parser.add_argument('--num-spheres', type=int, default=256,
                        help='Number of sphere primitives (default: 256)')
    parser.add_argument('--num-epochs', type=int, default=500,
                        help='Number of training epochs (default: 500)')
    parser.add_argument('--learning-rate', type=float, default=0.0005,
                        help='Learning rate (default: 0.0005)')
    parser.add_argument('--device', type=str, default=None,
                        choices=['cuda', 'cpu'],
                        help='Device to use (default: auto-detect, currently forced to cpu)')
    parser.add_argument('--use-additional-losses', action='store_true',
                        help='Enable additional regularization losses')
    parser.add_argument('--overlap-weight', type=float, default=0.01,
                        help='Weight for sphere overlap loss (default: 0.01)')
    parser.add_argument('--radius-weight', type=float, default=0.01,
                        help='Weight for radius regularization loss (default: 0.01)')
    parser.add_argument('--coverage-weight', type=float, default=0.05,
                        help='Weight for coverage loss (default: 0.05)')
    parser.add_argument('--surface-weight', type=float, default=0.01,
                        help='Weight for surface point loss (default: 0.01)')
    
    args = parser.parse_args()
    name = args.object

    filepath = os.path.join(MODELS_LOCATION, name, 'surface_points.ply')
    pcd_model = trimesh.load(filepath)

    points, values = open_model(name)
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    device = "cpu"  # Currently forced to CPU
    points = torch.from_numpy(points).float().to(device)
    values = torch.from_numpy(values).float().to(device)
    surface_pointcloud = torch.from_numpy(pcd_model.vertices).float().to(device)

    print(f"\nTraining Configuration:")
    print(f"  Object: {args.object}")
    print(f"  Number of spheres: {args.num_spheres}")
    print(f"  Epochs: {args.num_epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Device: {device}")
    print(f"  Additional losses: {args.use_additional_losses}")
    if args.use_additional_losses:
        print(f"    - Overlap weight: {args.overlap_weight}")
        print(f"    - Radius weight: {args.radius_weight}")
        print(f"    - Coverage weight: {args.coverage_weight}")
        print(f"    - Surface weight: {args.surface_weight}")
    print()

    model = SphereNet(num_spheres=args.num_spheres).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    for i in range(args.num_epochs):
        optimizer.zero_grad()
        sphere_sdf, sphere_params = model(
            surface_pointcloud.unsqueeze(0).transpose(2, 1), points
        )
        ### Explain why the following line is necessary and what does it do###
        sphere_sdf = bsmin(sphere_sdf, dim=-1).to(device)

        ### Your code here ###
        ### Determine the loss function to train the model, i.e. the mean squared error between gt sdf field and predicted sdf field. ###
        ### Bonus: Design additional losses that helps to achieve a better result. ###
        # sphere_sdf is the predicted sdf values for the points
        # values is the ground truth sdf values for the points (from the dataset)
        
        # Primary reconstruction loss: MSE between predicted and GT SDF
        diff = sphere_sdf - values
        mseloss = torch.mean(diff ** 2)
        
        # Additional regularization losses (optional)
        loss_components = {'mse': mseloss.item()}
        
        if args.use_additional_losses:
            # 1. Overlap loss: discourage overlapping spheres
            loss_overlap = sphere_overlap_loss(sphere_params)
            loss_components['overlap'] = loss_overlap.item()
            
            # 2. Radius regularization: prevent degenerate spheres
            loss_radius = sphere_radius_regularization(sphere_params)
            loss_components['radius'] = loss_radius.item()
            
            # 3. Coverage loss: ensure inside points are covered by spheres
            loss_coverage = sphere_coverage_loss(sphere_params, points, values)
            loss_components['coverage'] = loss_coverage.item()
            
            # 4. Surface loss: encourage spheres near surface points
            loss_surface = surface_point_loss(sphere_params, surface_pointcloud)
            loss_components['surface'] = loss_surface.item()
            
            # Combined loss with weights
            loss = (mseloss + 
                    args.overlap_weight * loss_overlap + 
                    args.radius_weight * loss_radius + 
                    args.coverage_weight * loss_coverage + 
                    args.surface_weight * loss_surface)
        else:
            loss = mseloss

        ### End of your code ###

        loss.backward()
        optimizer.step()
        
        # Print loss components
        if i % 10 == 0:
            loss_str = f"Iteration {i}, Total Loss: {loss.item():.6f}"
            for key, value in loss_components.items():
                loss_str += f" | {key}: {value:.6f}"
            print(loss_str)
        
    output_dir = f"./spherenet_models/{name}"
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, f"sphere_params_{args.num_spheres}.npy"), sphere_params.cpu().detach().numpy())
    
    # Save the trained model
    model_save_path = os.path.join(output_dir, f"spherenet_{args.num_spheres}.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'num_spheres': args.num_spheres,
        'object_name': args.object,
    }, model_save_path)
    print(f"Model saved to {model_save_path}")
    
    print(sphere_params)

    visualise_spheres(sphere_params, reference_model=pcd_model, save_path=os.path.join(output_dir, f"spheres_{args.num_spheres}.obj"))


if __name__ == "__main__":
    main()
