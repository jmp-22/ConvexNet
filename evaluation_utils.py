import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
import pandas as pd
from typing import Dict, List, Tuple

# ============================================================================
# METRIC 1: VOLUMETRIC IoU
# ============================================================================

def compute_volumetric_iou(model, points, occupancy, n_test_points=50000, device='cuda'):
    """
    Compute Intersection over Union using dense point sampling.
    
    This is different from training - we sample NEW test points to avoid
    overfitting bias.
    
    Args:
        model: Trained ConvexPrimitives model
        points: [N, 3] ground truth points (for bounding box)
        occupancy: [N] ground truth occupancy
        n_test_points: Number of test points to sample
        device: 'cuda' or 'cpu'
        
    Returns:
        iou: Intersection over Union score [0, 1]
        accuracy: Classification accuracy
        precision: Precision score
        recall: Recall score
    """
    model.eval()
    
    # Determine sampling region from ground truth points
    if isinstance(points, torch.Tensor):
        points_np = points.cpu().numpy()
    else:
        points_np = points
    
    # Sample test points uniformly in bounding box (with padding)
    bbox_min = points_np.min(axis=0) - 0.1
    bbox_max = points_np.max(axis=0) + 0.1
    
    test_points = np.random.uniform(
        bbox_min, bbox_max, 
        size=(n_test_points, 3)
    ).astype(np.float32)
    
    # Get ground truth occupancy for test points
    # Use nearest neighbor from training set as proxy
    tree = cKDTree(points_np)
    distances, indices = tree.query(test_points, k=1)
    
    if isinstance(occupancy, torch.Tensor):
        occupancy_np = occupancy.cpu().numpy()
    else:
        occupancy_np = occupancy
    
    gt_occupancy = occupancy_np[indices]
    
    # Get predicted occupancy
    test_points_torch = torch.tensor(test_points, dtype=torch.float32, device=device)
    
    with torch.no_grad():
        # Process in batches to avoid OOM
        batch_size = 10000
        pred_occupancy = []
        
        for i in range(0, n_test_points, batch_size):
            batch = test_points_torch[i:i+batch_size]
            pred = model(batch)
            pred_occupancy.append(pred.cpu().numpy())
        
        pred_occupancy = np.concatenate(pred_occupancy)
    
    # Threshold predictions
    pred_binary = (pred_occupancy > 0.5).astype(float)
    gt_binary = (gt_occupancy > 0.5).astype(float)
    
    # Compute IoU
    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()
    iou = intersection / (union + 1e-8)
    
    # Compute additional metrics
    accuracy = (pred_binary == gt_binary).mean()
    
    true_pos = np.logical_and(pred_binary, gt_binary).sum()
    pred_pos = pred_binary.sum()
    actual_pos = gt_binary.sum()
    
    precision = true_pos / (pred_pos + 1e-8)
    recall = true_pos / (actual_pos + 1e-8)
    
    model.train()
    
    return {
        'iou': float(iou),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall)
    }


# ============================================================================
# METRIC 2A: CHAMFER DISTANCE
# ============================================================================

def sample_surface_points(meshes, n_points=10000):
    """
    Sample points uniformly on mesh surfaces.
    
    Args:
        meshes: List of trimesh objects or single trimesh
        n_points: Number of points to sample
        
    Returns:
        surface_points: [n_points, 3] array
    """
    if not isinstance(meshes, list):
        meshes = [meshes]
    
    # Combine all meshes
    combined = trimesh.util.concatenate(meshes)
    
    # Sample uniformly by area
    surface_points, _ = trimesh.sample.sample_surface(combined, n_points)
    
    return surface_points


def compute_chamfer_distance(pred_meshes, gt_points, gt_occupancy, 
                            n_sample_points=10000):
    """
    Compute Chamfer Distance between predicted surface and ground truth surface.
    
    Chamfer Distance = average of:
      - Distance from each pred point to nearest GT point
      - Distance from each GT point to nearest pred point
    
    Args:
        pred_meshes: List of trimesh objects (predicted convexes)
        gt_points: [N, 3] ground truth points
        gt_occupancy: [N] ground truth occupancy
        n_sample_points: Points to sample from each surface
        
    Returns:
        chamfer_dist: Chamfer distance (lower is better)
        hausdorff_dist: Hausdorff distance (max nearest-neighbor distance)
    """
    # Sample points on predicted surface
    pred_surface = sample_surface_points(pred_meshes, n_sample_points)
    
    # Extract ground truth surface points (points inside the shape)
    if isinstance(gt_points, torch.Tensor):
        gt_points = gt_points.cpu().numpy()
    if isinstance(gt_occupancy, torch.Tensor):
        gt_occupancy = gt_occupancy.cpu().numpy()
    
    gt_surface = gt_points[gt_occupancy > 0.5]
    
    # Downsample GT surface if too large
    if len(gt_surface) > n_sample_points:
        indices = np.random.choice(len(gt_surface), n_sample_points, replace=False)
        gt_surface = gt_surface[indices]
    
    # Build KD-trees for efficient nearest neighbor
    tree_pred = cKDTree(pred_surface)
    tree_gt = cKDTree(gt_surface)
    
    # Pred -> GT distances
    dist_pred_to_gt, _ = tree_gt.query(pred_surface, k=1)
    
    # GT -> Pred distances
    dist_gt_to_pred, _ = tree_pred.query(gt_surface, k=1)
    
    # Chamfer distance (symmetric)
    chamfer_dist = (dist_pred_to_gt.mean() + dist_gt_to_pred.mean()) / 2
    
    # Hausdorff distance (worst-case)
    hausdorff_dist = max(dist_pred_to_gt.max(), dist_gt_to_pred.max())
    
    return {
        'chamfer_distance': float(chamfer_dist),
        'hausdorff_distance': float(hausdorff_dist),
        'pred_to_gt_mean': float(dist_pred_to_gt.mean()),
        'gt_to_pred_mean': float(dist_gt_to_pred.mean())
    }


# ============================================================================
# METRIC 2B: F-SCORE AT THRESHOLD
# ============================================================================

def compute_fscore_at_threshold(pred_meshes, gt_points, gt_occupancy,
                                threshold=0.01, n_sample_points=10000):
    """
    Compute F-Score at a distance threshold τ.
    
    A predicted point is "correct" if it's within threshold of GT surface.
    
    Args:
        pred_meshes: List of trimesh objects
        gt_points: [N, 3] ground truth points
        gt_occupancy: [N] ground truth occupancy
        threshold: Distance threshold τ (e.g., 0.01 = 1% of shape size)
        n_sample_points: Points to sample
        
    Returns:
        f_score: F1 score at threshold
        precision_tau: Precision at threshold
        recall_tau: Recall at threshold
    """
    # Sample surfaces
    pred_surface = sample_surface_points(pred_meshes, n_sample_points)
    
    if isinstance(gt_points, torch.Tensor):
        gt_points = gt_points.cpu().numpy()
    if isinstance(gt_occupancy, torch.Tensor):
        gt_occupancy = gt_occupancy.cpu().numpy()
    
    gt_surface = gt_points[gt_occupancy > 0.5]
    
    if len(gt_surface) > n_sample_points:
        indices = np.random.choice(len(gt_surface), n_sample_points, replace=False)
        gt_surface = gt_surface[indices]
    
    # Build trees
    tree_pred = cKDTree(pred_surface)
    tree_gt = cKDTree(gt_surface)
    
    # Precision: how many pred points are within threshold of GT?
    dist_pred_to_gt, _ = tree_gt.query(pred_surface, k=1)
    precision_tau = (dist_pred_to_gt < threshold).mean()
    
    # Recall: how many GT points are within threshold of pred?
    dist_gt_to_pred, _ = tree_pred.query(gt_surface, k=1)
    recall_tau = (dist_gt_to_pred < threshold).mean()
    
    # F-Score
    if precision_tau + recall_tau > 0:
        f_score = 2 * (precision_tau * recall_tau) / (precision_tau + recall_tau)
    else:
        f_score = 0.0
    
    return {
        'f_score': float(f_score),
        'precision_at_threshold': float(precision_tau),
        'recall_at_threshold': float(recall_tau),
        'threshold': threshold
    }


# ============================================================================
# COMPREHENSIVE EVALUATION
# ============================================================================

def evaluate_model_comprehensive(model, points, occupancy, pred_meshes=None,
                                device='cuda', n_test_points=50000):
    """
    Run all evaluation metrics on a trained model.
    
    Args:
        model: Trained ConvexPrimitives model
        points: [N, 3] ground truth points
        occupancy: [N] ground truth occupancy
        pred_meshes: Optional pre-extracted meshes (if None, will extract)
        device: 'cuda' or 'cpu'
        n_test_points: Number of test points for IoU
        
    Returns:
        metrics: Dictionary with all metrics
    """
    print("=" * 60)
    print("COMPREHENSIVE EVALUATION")
    print("=" * 60)
    
    metrics = {}
    
    # 1. Volumetric IoU
    print("\n[1/3] Computing Volumetric IoU...")
    iou_metrics = compute_volumetric_iou(model, points, occupancy, 
                                        n_test_points, device)
    metrics.update(iou_metrics)
    
    print(f"  IoU: {iou_metrics['iou']:.4f}")
    print(f"  Accuracy: {iou_metrics['accuracy']:.4f}")
    print(f"  Precision: {iou_metrics['precision']:.4f}")
    print(f"  Recall: {iou_metrics['recall']:.4f}")
    
    # 2. Extract meshes if not provided
    if pred_meshes is None:
        print("\n[2/3] Extracting meshes...")
        from mesh_extraction import extract_all_convex_meshes
        pred_meshes, _ = extract_all_convex_meshes(model, device)
        
        if len(pred_meshes) == 0:
            print("  Warning: No valid meshes extracted. Skipping surface metrics.")
            return metrics
    
    # 3. Chamfer Distance
    print("\n[3/3] Computing Chamfer Distance...")
    chamfer_metrics = compute_chamfer_distance(pred_meshes, points, occupancy)
    metrics.update(chamfer_metrics)
    
    print(f"  Chamfer Distance: {chamfer_metrics['chamfer_distance']:.6f}")
    print(f"  Hausdorff Distance: {chamfer_metrics['hausdorff_distance']:.6f}")
    
    # 4. F-Score at multiple thresholds
    print("\nComputing F-Scores at multiple thresholds...")
    for tau in [0.01, 0.02, 0.05]:
        fscore_metrics = compute_fscore_at_threshold(pred_meshes, points, 
                                                     occupancy, threshold=tau)
        metrics[f'f_score_tau_{tau}'] = fscore_metrics['f_score']
        print(f"  F-Score @ τ={tau}: {fscore_metrics['f_score']:.4f}")
    
    print("\n" + "=" * 60)
    
    return metrics


# ============================================================================
# BASELINE IMPLEMENTATIONS
# ============================================================================

def baseline_bounding_box(points, occupancy):
    """
    Baseline 1: Axis-aligned bounding box
    
    Returns a simple bounding box as the "reconstruction"
    """
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    if isinstance(occupancy, torch.Tensor):
        occupancy = occupancy.cpu().numpy()
    
    inside_points = points[occupancy > 0.5]
    
    bbox_min = inside_points.min(axis=0)
    bbox_max = inside_points.max(axis=0)
    
    # Create box mesh
    box = trimesh.creation.box(
        extents=bbox_max - bbox_min,
        transform=trimesh.transformations.translation_matrix(
            (bbox_min + bbox_max) / 2
        )
    )
    
    return [box]


def baseline_convex_hull(points, occupancy):
    """
    Baseline 2: Single convex hull of all inside points
    """
    from scipy.spatial import ConvexHull
    
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    if isinstance(occupancy, torch.Tensor):
        occupancy = occupancy.cpu().numpy()
    
    inside_points = points[occupancy > 0.5]
    
    try:
        hull = ConvexHull(inside_points)
        mesh = trimesh.Trimesh(
            vertices=inside_points,
            faces=hull.simplices
        )
        return [mesh]
    except:
        # Fallback to bounding box if convex hull fails
        return baseline_bounding_box(points, occupancy)


def evaluate_baseline(baseline_name, points, occupancy, n_test_points=50000):
    """
    Evaluate a baseline method.
    
    Args:
        baseline_name: 'bbox' or 'convex_hull'
        points: Ground truth points
        occupancy: Ground truth occupancy
        n_test_points: Test points for IoU
        
    Returns:
        metrics: Dictionary of baseline metrics
    """
    print(f"\nEvaluating baseline: {baseline_name}")
    
    # Get baseline meshes
    if baseline_name == 'bbox':
        baseline_meshes = baseline_bounding_box(points, occupancy)
    elif baseline_name == 'convex_hull':
        baseline_meshes = baseline_convex_hull(points, occupancy)
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")
    
    # For IoU, we need to convert mesh to occupancy function
    # Sample test points and check if inside baseline mesh
    if isinstance(points, torch.Tensor):
        points_np = points.cpu().numpy()
    else:
        points_np = points
    
    bbox_min = points_np.min(axis=0) - 0.1
    bbox_max = points_np.max(axis=0) + 0.1
    
    test_points = np.random.uniform(bbox_min, bbox_max, 
                                   size=(n_test_points, 3))
    
    # Get GT occupancy for test points
    tree = cKDTree(points_np)
    _, indices = tree.query(test_points, k=1)
    
    if isinstance(occupancy, torch.Tensor):
        occupancy_np = occupancy.cpu().numpy()
    else:
        occupancy_np = occupancy
    
    gt_occupancy = occupancy_np[indices]
    gt_binary = (gt_occupancy > 0.5).astype(float)
    
    # Check if test points are inside baseline mesh
    combined = trimesh.util.concatenate(baseline_meshes)
    pred_binary = combined.contains(test_points).astype(float)
    
    # Compute metrics
    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()
    iou = intersection / (union + 1e-8)
    
    accuracy = (pred_binary == gt_binary).mean()
    
    true_pos = np.logical_and(pred_binary, gt_binary).sum()
    pred_pos = pred_binary.sum()
    actual_pos = gt_binary.sum()
    
    precision = true_pos / (pred_pos + 1e-8)
    recall = true_pos / (actual_pos + 1e-8)
    
    # Chamfer distance
    chamfer_metrics = compute_chamfer_distance(baseline_meshes, points, occupancy)
    
    metrics = {
        'iou': float(iou),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'chamfer_distance': chamfer_metrics['chamfer_distance']
    }
    
    print(f"  IoU: {iou:.4f}")
    print(f"  Chamfer: {chamfer_metrics['chamfer_distance']:.6f}")
    
    return metrics


# ============================================================================
# COMPARISON TABLE GENERATION
# ============================================================================

def create_comparison_table(results_dict: Dict[str, Dict[str, float]], 
                           save_path='comparison_table.csv'):
    """
    Create a comparison table of all methods across all shapes.
    
    Args:
        results_dict: Nested dict like:
            {
                'dog': {'baseline': {...}, 'ours': {...}},
                'hand': {'baseline': {...}, 'ours': {...}},
                ...
            }
        save_path: Where to save CSV
        
    Returns:
        df: pandas DataFrame with comparison
    """
    rows = []
    
    for shape_name, methods in results_dict.items():
        baseline = methods.get('baseline', {})
        ours = methods.get('ours', {})
        
        row = {
            'Shape': shape_name,
            'Baseline IoU': baseline.get('iou', 0),
            'Ours IoU': ours.get('iou', 0),
            'IoU Improvement': ours.get('iou', 0) - baseline.get('iou', 0),
            'Baseline Chamfer': baseline.get('chamfer_distance', 0),
            'Ours Chamfer': ours.get('chamfer_distance', 0),
            'Chamfer Improvement': baseline.get('chamfer_distance', 0) - ours.get('chamfer_distance', 0),
        }
        rows.append(row)
    
    # Add average row
    df = pd.DataFrame(rows)
    avg_row = {
        'Shape': 'AVERAGE',
        'Baseline IoU': df['Baseline IoU'].mean(),
        'Ours IoU': df['Ours IoU'].mean(),
        'IoU Improvement': df['IoU Improvement'].mean(),
        'Baseline Chamfer': df['Baseline Chamfer'].mean(),
        'Ours Chamfer': df['Ours Chamfer'].mean(),
        'Chamfer Improvement': df['Chamfer Improvement'].mean(),
    }
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)
    
    # Save
    df.to_csv(save_path, index=False, float_format='%.4f')
    print(f"\nComparison table saved to: {save_path}")
    print("\n" + df.to_string(index=False))
    
    return df

# ============================================================================
# LOADING AND EVALUATING SPHERENET BASELINE
# ============================================================================

def load_spherenet_model(checkpoint_path, model_class, **model_kwargs):
    """
    Load a SphereNet baseline model
    
    Args:
        checkpoint_path: Path to .pth file
        model_class: The SphereNet class (you need to import this)
        **model_kwargs: Model hyperparameters (num_spheres, etc.)
    
    Returns:
        model: Loaded SphereNet model ready for evaluation
    """
    # Create model instance
    model = model_class(**model_kwargs)
    
    # Load weights
    checkpoint = torch.load(checkpoint_path)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        # If saved with additional info
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            # Assume it's just the state dict
            model.load_state_dict(checkpoint)
    else:
        # Old format: just the state dict
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model


def evaluate_sdf_model(sdf_model, points, occupancy, device='cuda', 
                       threshold=0.0):
    """
    Evaluate a model that outputs SDF values
    
    Args:
        sdf_model: Model that outputs signed distance values
        points: Test points [N, 3]
        occupancy: Ground truth occupancy [N]
        device: 'cuda' or 'cpu'
        threshold: SDF threshold (negative = inside, positive = outside)
    
    Returns:
        metrics: Dictionary with IoU, accuracy, etc.
    """
    sdf_model = sdf_model.to(device)
    sdf_model.eval()
    
    points_torch = torch.tensor(points, dtype=torch.float32, device=device)
    
    with torch.no_grad():
        # Get SDF predictions
        batch_size = 10000
        sdf_values = []
        
        for i in range(0, len(points), batch_size):
            batch = points_torch[i:i+batch_size]
            sdf = sdf_model(batch)
            sdf_values.append(sdf.cpu().numpy())
        
        sdf_values = np.concatenate(sdf_values)
    
    # Convert SDF to occupancy: negative = inside
    pred_occupancy = (sdf_values < threshold).astype(float)
    
    if isinstance(occupancy, torch.Tensor):
        occupancy = occupancy.cpu().numpy()
    
    gt_binary = (occupancy > 0.5).astype(float)
    
    # Compute metrics
    intersection = np.logical_and(pred_occupancy, gt_binary).sum()
    union = np.logical_or(pred_occupancy, gt_binary).sum()
    iou = intersection / (union + 1e-8)
    
    accuracy = (pred_occupancy == gt_binary).mean()
    
    true_pos = np.logical_and(pred_occupancy, gt_binary).sum()
    pred_pos = pred_occupancy.sum()
    actual_pos = gt_binary.sum()
    
    precision = true_pos / (pred_pos + 1e-8)
    recall = true_pos / (actual_pos + 1e-8)
    
    print(f"IoU: {iou:.4f} | Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | Recall: {recall:.4f}")
    
    return {
        'iou': float(iou),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall)
    }


# ============================================================================
# COMPARING YOUR MODEL VS SPHERENET
# ============================================================================

def compare_convexnet_vs_spherenet(convex_model_path, spherenet_model_path,
                                   spherenet_class, points, occupancy,
                                   K=16, H=25, num_spheres=32):
    """
    Complete comparison between ConvexNet and SphereNet
    
    Args:
        convex_model_path: Path to your trained ConvexNet .pth
        spherenet_model_path: Path to SphereNet .pth
        spherenet_class: The SphereNet model class
        points: Ground truth points
        occupancy: Ground truth occupancy
        K, H: Your model hyperparameters
        num_spheres: SphereNet hyperparameters
    
    Returns:
        comparison: Dictionary with both results
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*60)
    print("LOADING MODELS")
    print("="*60)
    
    # Load ConvexNet (yours)
    print("\nLoading ConvexNet...")
    from your_training_module import ConvexPrimitives
    convex_model = ConvexPrimitives(K=K, H=H)
    convex_model.load_state_dict(torch.load(convex_model_path))
    convex_model = convex_model.to(device)
    convex_model.eval()
    print(f"  Parameters: K={K}, H={H}")
    
    # Load SphereNet
    print("\nLoading SphereNet...")
    spherenet_model = load_spherenet_model(
        spherenet_model_path, 
        spherenet_class,
        num_spheres=num_spheres
    )
    spherenet_model = spherenet_model.to(device)
    print(f"  Parameters: num_spheres={num_spheres}")
    
    print("\n" + "="*60)
    print("EVALUATING CONVEXNET (OURS)")
    print("="*60)
    
    # Evaluate ConvexNet
    from evaluation_metrics import evaluate_model_comprehensive
    convex_metrics = evaluate_model_comprehensive(
        convex_model, points, occupancy, device=device
    )
    
    print("\n" + "="*60)
    print("EVALUATING SPHERENET (BASELINE)")
    print("="*60)
    
    # Evaluate SphereNet
    spherenet_metrics = evaluate_sdf_model(
        spherenet_model, points, occupancy, device=device
    )
    
    print(f"\n  IoU: {spherenet_metrics['iou']:.4f}")
    print(f"  Accuracy: {spherenet_metrics['accuracy']:.4f}")
    print(f"  Precision: {spherenet_metrics['precision']:.4f}")
    print(f"  Recall: {spherenet_metrics['recall']:.4f}")
    
    # For Chamfer distance, we need to extract SphereNet geometry
    print("\nExtracting SphereNet geometry for Chamfer distance...")
    spherenet_meshes = extract_spherenet_meshes(spherenet_model, device)
    
    from evaluation_metrics import compute_chamfer_distance
    spherenet_chamfer = compute_chamfer_distance(
        spherenet_meshes, points, occupancy
    )
    spherenet_metrics.update(spherenet_chamfer)
    
    print(f"  Chamfer Distance: {spherenet_chamfer['chamfer_distance']:.6f}")
    
    # Create comparison
    comparison = {
        'ours_convexnet': convex_metrics,
        'baseline_spherenet': spherenet_metrics
    }
    
    return comparison


def extract_spherenet_meshes(spherenet_model, device='cuda'):
    """
    Extract sphere meshes from SphereNet for visualization/Chamfer distance
    
    Args:
        spherenet_model: Trained SphereNet model
        device: 'cuda' or 'cpu'
    
    Returns:
        meshes: List of sphere trimesh objects
    """
    import trimesh
    
    spherenet_model.eval()
    
    # Extract sphere parameters (centers and radii)
    # This depends on SphereNet's architecture - adjust as needed
    with torch.no_grad():
        # Assuming SphereNet has attributes like:
        # - sphere_centers: [num_spheres, 3]
        # - sphere_radii: [num_spheres]
        
        if hasattr(spherenet_model, 'sphere_centers'):
            centers = spherenet_model.sphere_centers.cpu().numpy()
            radii = spherenet_model.sphere_radii.cpu().numpy()
        else:
            # Alternative: forward pass might output sphere params
            # You'll need to adjust based on SphereNet's actual interface
            raise NotImplementedError("Need to extract sphere parameters from SphereNet")
    
    # Create sphere meshes
    meshes = []
    for center, radius in zip(centers, radii):
        if radius > 1e-6:  # Skip degenerate spheres
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=radius)
            sphere.apply_translation(center)
            meshes.append(sphere)
    
    return meshes

# ============================================================================
# USAGE EXAMPLE
# ============================================================================

# if __name__ == '__main__':
#     """
#     Example: Evaluate on all 5 shapes and create comparison table
#     """
    
#     # Example structure:
#     # shapes = ['dog', 'hand', 'pot', 'sofa', 'rod']
#     # results = {}
#     #
#     # for shape_name in shapes:
#     #     # Load data
#     #     data = np.load(f'{shape_name}.npz')
#     #     points = data['points']
#     #     occupancy = data['occupancy']
#     #     
#     #     # Evaluate baseline
#     #     baseline_metrics = evaluate_baseline('convex_hull', points, occupancy)
#     #     
#     #     # Evaluate your model
#     #     model = load_trained_model(f'{shape_name}_model.pth')
#     #     our_metrics = evaluate_model_comprehensive(model, points, occupancy)
#     #     
#     #     results[shape_name] = {
#     #         'baseline': baseline_metrics,
#     #         'ours': our_metrics
#     #     }
#     #
#     # # Create comparison table
#     # df = create_comparison_table(results, 'results_table.csv')
    
#     print("Evaluation module loaded. Import functions to use them.")