"""
Extract and visualize 3D meshes from trained ConvexNet models.
Converts learned convex primitives (plane parameters) into explicit mesh geometry.
"""

import numpy as np
import torch
import trimesh
from scipy.spatial import ConvexHull
from itertools import combinations
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
import os

from utils.convex import ConvexPrimitives
from utils.defaults import (DOG, MODELS, DATA_DIR, CONVEX_MODELS_DIR)

# ============================================================================
# MESH EXTRACTION FROM LEARNED CONVEX PARAMETERS
# ============================================================================

def extract_convex_mesh(normals, offsets, translation=None, tolerance=1e-5):
    """
    Extract a 3D mesh from a single convex primitive defined by half-spaces.
    
    IMPORTANT: The model defines planes in WORLD SPACE, not local space.
    The translation parameter is NOT used because planes already encode position.
    
    Algorithm:
    1. Normalize plane normals to unit length
    2. Find all vertices by intersecting triplets of planes
    3. Filter vertices that satisfy ALL plane constraints (inside the convex)
    4. Compute convex hull of valid vertices to get mesh faces
    
    Mathematical formulation:
    - Each half-space is defined by: n·x + d ≤ 0
    - A point x is inside the convex if it satisfies all half-spaces
    - Vertices are found by solving: n_i·x + d_i = 0 for three planes (i,j,k)
    
    Args:
        normals: [H, 3] numpy array of plane normals
        offsets: [H] numpy array of plane offsets (d values in n·x + d = 0)
        translation: [3] numpy array (UNUSED - kept for API compatibility)
        tolerance: Numerical tolerance for constraint validation (default: 1e-5)
        
    Returns:
        mesh: trimesh.Trimesh object or None if extraction fails
    """
    H = len(normals)
    
    # Step 1: Normalize normals to unit length for numerical stability
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / (norms + 1e-8)
    
    # Step 2: Find candidate vertices by intersecting plane triplets
    # We need exactly 3 planes to uniquely determine a vertex in 3D
    vertices = []
    
    for i, j, k in combinations(range(H), 3):
        # Solve the linear system: 
        # n_i·x + d_i = 0
        # n_j·x + d_j = 0  
        # n_k·x + d_k = 0
        # This is written as A·x = b where A = [n_i; n_j; n_k] and b = -[d_i; d_j; d_k]
        
        A = np.array([normals[i], normals[j], normals[k]])  # 3x3 matrix
        b = -np.array([offsets[i], offsets[j], offsets[k]])  # 3x1 vector
        
        # Check if planes are not parallel (determinant != 0)
        # If det ≈ 0, planes are parallel/coplanar and don't have unique intersection
        det = np.linalg.det(A)
        if np.abs(det) < 1e-6:
            continue  # Skip parallel or nearly parallel planes
        
        try:
            # Solve for the intersection point
            vertex = np.linalg.solve(A, b)
            
            # Step 3: Validate - check if this vertex satisfies ALL plane constraints
            # For a point to be inside the convex: n·x + d ≤ 0 for all planes
            # If any constraint is violated (n·x + d > 0), point is outside
            signed_distances = normals @ vertex + offsets
            
            # If all signed distances are ≤ tolerance, vertex is valid
            # Small positive tolerance accounts for numerical errors
            if np.all(signed_distances <= tolerance):
                vertices.append(vertex)
                
        except np.linalg.LinAlgError:
            continue  # Singular matrix (shouldn't happen if det check passed), skip
    
    # Need at least 4 non-coplanar points to form a 3D convex hull
    if len(vertices) < 4:
        return None
    
    vertices = np.array(vertices)
    
    # Remove duplicate vertices (can occur when >3 planes meet at a point)
    # Use unique with tolerance for floating point comparison
    vertices = np.unique(np.round(vertices, decimals=8), axis=0)
    
    if len(vertices) < 4:
        return None
    
    try:
        # Step 4: Compute convex hull to get triangular faces
        # ConvexHull uses Qhull library to compute faces from vertices
        hull = ConvexHull(vertices)
        
        # Create trimesh object from vertices and faces
        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=hull.simplices,
            process=False  # Don't auto-process to preserve exact geometry
        )
        
        # NOTE: We do NOT apply translation because the plane equations
        # are already defined in world space. The translation parameter
        # is kept for API compatibility but is not used.
        
        return mesh
        
    except Exception as e:
        # ConvexHull can fail if points are degenerate (coplanar, collinear, etc.)
        print(f"Failed to create convex hull: {e}")
        return None


def extract_all_convex_meshes(model, logging=True, device='cpu'):
    """
    Extract meshes for all K convex primitives in the model.
    
    IMPORTANT: Planes are defined in world space, so translations are NOT applied.
    The translation parameters in the model may be used for regularization losses
    but do not affect the geometric definition of the convexes.
    
    Args:
        model: Trained ConvexPrimitives PyTorch model
        logging: Whether to log output or not
        device: Device where model is located
        
    Returns:
        meshes: List of trimesh.Trimesh objects (one per valid convex)
        valid_indices: List of indices (which convexes were successfully extracted)
    """
    model.eval()
    
    meshes = []
    valid_indices = []
    failed_reasons = []
        
    # Extract learned parameters as numpy arrays
    with torch.no_grad():
        normals = model.plane_normals.cpu().numpy()       # [K, H, 3]
        offsets = model.plane_offsets.cpu().numpy()       # [K, H]

    if logging:
        print(f"Extracting meshes from {model.K} convex primitives...")
        print(f"Each convex has {model.H} planes")
        print(f"NOTE: Planes are in world space (translations not applied)\n")
    
    # Process each convex primitive
    for k in range(model.K):
        mesh = extract_convex_mesh(
            normals=normals[k],      # [H, 3]
            offsets=offsets[k],      # [H]
            translation=None         # Not used anymore
        )
        
        if mesh is not None and len(mesh.vertices) > 0:
            meshes.append(mesh)
            valid_indices.append(k)
            if logging: print(f"  ✓ Convex {k:2d}: {len(mesh.vertices):4d} vertices, {len(mesh.faces):4d} faces")
        else:
            failed_reasons.append(k)
            if logging: print(f"  ✗ Convex {k:2d}: Failed to extract (degenerate or no valid vertices)")

    if logging:
        print(f"\n{'='*60}")
        print(f"Successfully extracted {len(meshes)}/{model.K} convex meshes")
        if failed_reasons:
            print(f"Failed convexes: {failed_reasons}")
        print(f"{'='*60}\n")
    
    model.train()
    return meshes, valid_indices


# ============================================================================
# VISUALIZATION
# ============================================================================

def set_axes_equal(ax):
    """
    Set 3D plot axes to equal scale.
    Makes sure the aspect ratio is correct for 3D visualization.
    """
    limits = np.array([
        ax.get_xlim3d(),
        ax.get_ylim3d(),
        ax.get_zlim3d(),
    ])
    
    origin = np.mean(limits, axis=1)
    radius = 0.5 * np.max(np.abs(limits[:, 1] - limits[:, 0]))
    
    ax.set_xlim3d([origin[0] - radius, origin[0] + radius])
    ax.set_ylim3d([origin[1] - radius, origin[1] + radius])
    ax.set_zlim3d([origin[2] - radius, origin[2] + radius])


def visualize_reconstruction(model, original_points=None, original_occupancy=None, 
                            save_path='reconstruction.png', device='cuda'):
    """
    Create a 3-panel visualization comparing original shape and reconstruction.
    
    Args:
        model: Trained ConvexPrimitives model
        original_points: [N, 3] array of original point cloud
        original_occupancy: [N] array of occupancy labels (0 or 1)
        save_path: Where to save the PNG image
        device: Device where model is located
    """
    # Extract all convex meshes
    meshes, valid_indices = extract_all_convex_meshes(model, device)
    
    if len(meshes) == 0:
        print("Warning: No valid meshes extracted!")
        return
    
    # Create figure with 3 subplots
    fig = plt.figure(figsize=(18, 6))
    
    # ========== Panel 1: Original Shape ==========
    if original_points is not None and original_occupancy is not None:
        ax1 = fig.add_subplot(131, projection='3d')
        
        # Extract inside points only
        inside_mask = original_occupancy > 0.5
        inside_points = original_points[inside_mask]
        
        # Downsample for performance (plot max 5000 points)
        if len(inside_points) > 5000:
            indices = np.random.choice(len(inside_points), 5000, replace=False)
            inside_points = inside_points[indices]
        
        ax1.scatter(inside_points[:, 0], inside_points[:, 1], inside_points[:, 2],
                   c='blue', s=1, alpha=0.6)
        ax1.set_title('Original Shape (Point Cloud)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        set_axes_equal(ax1)
    
    # ========== Panel 2: Individual Convexes (Colored) ==========
    ax2 = fig.add_subplot(132, projection='3d')
    
    # Use different colors for each convex
    import matplotlib.cm as cm
    colors = cm.rainbow(np.linspace(0, 1, len(meshes)))
    
    for i, mesh in enumerate(meshes):
        vertices = mesh.vertices
        faces = mesh.faces
        
        # Plot each convex with transparency so we can see overlap
        ax2.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                        triangles=faces, alpha=0.4, color=colors[i], 
                        edgecolor='black', linewidth=0.1)
    
    ax2.set_title(f'Individual Convexes (n={len(meshes)})', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    set_axes_equal(ax2)
    
    # ========== Panel 3: Combined Reconstruction ==========
    ax3 = fig.add_subplot(133, projection='3d')
    
    for mesh in meshes:
        vertices = mesh.vertices
        faces = mesh.faces
        
        # Plot all convexes in uniform color to show final result
        ax3.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                        triangles=faces, alpha=0.3, color='green',
                        edgecolor='darkgreen', linewidth=0.2)
    
    ax3.set_title('Combined Reconstruction', fontsize=14, fontweight='bold')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    set_axes_equal(ax3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to {save_path}")
    plt.close()


def export_convex_meshes(model, output_path='convex_reconstruction.obj', device='cuda'):
    """
    Export all convex meshes as a single combined OBJ file.
    
    Args:
        model: Trained ConvexPrimitives model
        output_path: Path to save OBJ file
        device: Device where model is located
        
    Returns:
        combined_mesh: The combined trimesh object
    """
    meshes, valid_indices = extract_all_convex_meshes(model, device)
    
    if len(meshes) == 0:
        print("No meshes to export!")
        return None
    
    # Combine all meshes into a single mesh
    combined_mesh = trimesh.util.concatenate(meshes)
    
    # Export to OBJ format
    combined_mesh.export(output_path)
    
    print(f"\n{'='*60}")
    print(f"Exported combined mesh to: {output_path}")
    print(f"  Total vertices: {len(combined_mesh.vertices):,}")
    print(f"  Total faces: {len(combined_mesh.faces):,}")
    print(f"  Number of convex primitives: {len(meshes)}")
    print(f"{'='*60}\n")
    
    return combined_mesh


def export_individual_convexes(model, output_dir='convex_meshes', device='cuda'):
    """
    Export each convex as a separate OBJ file for analysis.
    
    Args:
        model: Trained ConvexPrimitives model
        output_dir: Directory to save individual OBJ files
        device: Device where model is located
    """
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    meshes, valid_indices = extract_all_convex_meshes(model, device)
    
    for i, (mesh, idx) in enumerate(zip(meshes, valid_indices)):
        output_path = os.path.join(output_dir, f'convex_{idx:02d}.obj')
        mesh.export(output_path)
    
    print(f"Exported {len(meshes)} individual convexes to {output_dir}/")


# ============================================================================
# INTERACTIVE VIEWING (OPTIONAL)
# ============================================================================

def view_reconstruction_interactive(model, device='cuda'):
    """
    Open an interactive 3D viewer to explore the reconstruction.
    Requires trimesh with pyglet or other viewer backend.
    
    Args:
        model: Trained ConvexPrimitives model
        device: Device where model is located
    """
    meshes, valid_indices = extract_all_convex_meshes(model, device)
    
    if len(meshes) == 0:
        print("No meshes to display!")
        return
    
    # Create a scene with all meshes
    scene = trimesh.Scene()
    
    # Add each convex with a different color
    import matplotlib.cm as cm
    colors = cm.rainbow(np.linspace(0, 1, len(meshes)))
    
    for i, mesh in enumerate(meshes):
        # Set color for this convex
        mesh.visual.vertex_colors = (colors[i] * 255).astype(np.uint8)
        scene.add_geometry(mesh, node_name=f'convex_{i}')
    
    # Show interactive viewer
    scene.show()


# ============================================================================
# USAGE EXAMPLE
# ============================================================================

def main():
    """
    Main function with command-line interface for mesh extraction
    """
    parser = argparse.ArgumentParser(description='Extract meshes from trained ConvexNet models')
    
    # Model selection
    parser.add_argument('--object', type=str, default=DOG,
                        choices=MODELS,
                        help='Object to extract mesh for (default: dog)')
    parser.add_argument('--num-convexes', type=int, default=16,
                        help='Number of convex primitives (default: 16)')
    parser.add_argument('--num-planes', type=int, default=15,
                        help='Number of planes per convex (default: 15)')
    parser.add_argument('--num-iterations', type=int, default=2500,
                        help='Number of training iterations (default: 2500)')
    
    # Output options
    parser.add_argument('--output-dir', type=str, default='extracted_meshes',
                        help='Directory to save extracted meshes (default: extracted_meshes)')
    parser.add_argument('--export-individual', action='store_true',
                        help='Export each convex as a separate OBJ file')
    parser.add_argument('--visualize', action='store_true',
                        help='Create visualization PNG')
    parser.add_argument('--interactive', action='store_true',
                        help='Open interactive 3D viewer')
    parser.add_argument('--model-path', type=str, nargs='?',
                        help='Path to the trained model file (optional)')
    
    # Device
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cuda', 'cpu'],
                        help='Device to use (default: cpu)')
    
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print(f"MESH EXTRACTION: {args.object.upper()}")
    print(f"{'='*70}")
    print(f"Configuration:")
    print(f"  Number of convexes: {args.num_convexes}")
    print(f"  Planes per convex: {args.num_planes}")
    print(f"  Training iterations: {args.num_iterations}")
    print(f"  Device: {args.device}")
    print(f"  Output directory: {args.output_dir}")
    print(f"{'='*70}\n")
    
    # Load model
    if args.model_path:
        model_path = args.model_path
        if not os.path.exists(model_path):
            print(f"ERROR: Specified model path does not exist: {model_path}")
            return
    else:
        model_name = f"{args.num_convexes}_{args.num_planes}_{args.num_iterations}.pth"
        model_path = os.path.join(CONVEX_MODELS_DIR, args.object, model_name)
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        print(f"Please train the model first using train_convex.py")
        return
    
    print(f"Loading model from: {model_path}")
    model = ConvexPrimitives(K=args.num_convexes, H=args.num_planes)
    model.load_state_dict(torch.load(model_path, map_location=args.device))
    model = model.to(args.device)
    model.eval()
    print("✓ Model loaded successfully\n")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Export combined mesh (always)
    output_filename = f"{args.object}_{args.num_convexes}_{args.num_planes}_{args.num_iterations}.obj"
    output_path = os.path.join(args.output_dir, output_filename)
    
    print("Extracting combined mesh...")
    combined_mesh = export_convex_meshes(model, output_path, device=args.device)
    
    if combined_mesh is None:
        print("ERROR: Failed to extract meshes")
        return
    
    # Export individual convexes if requested
    if args.export_individual:
        individual_dir = os.path.join(
            args.output_dir, 
            f"{args.object}_{args.num_convexes}_{args.num_planes}_parts"
        )
        print(f"\nExporting individual convexes to {individual_dir}/...")
        export_individual_convexes(model, individual_dir, device=args.device)
    
    # Create visualization if requested
    if args.visualize:
        # Load original data for comparison
        data_path = os.path.join(DATA_DIR, args.object, "points_occupancy.npz")
        
        if os.path.exists(data_path):
            print("\nCreating visualization...")
            data = np.load(data_path)
            points = data['points']
            occupancy = data['occupancy']
            
            viz_filename = f"{args.object}_{args.num_convexes}_{args.num_planes}_reconstruction.png"
            viz_path = os.path.join(args.output_dir, viz_filename)
            
            visualize_reconstruction(
                model, points, occupancy, 
                save_path=viz_path, 
                device=args.device
            )
        else:
            print(f"Warning: Original data not found at {data_path}")
            print("Skipping visualization...")
    
    # Interactive viewing if requested
    if args.interactive:
        print("\nOpening interactive viewer...")
        print("(Close the viewer window to continue)")
        view_reconstruction_interactive(model, device=args.device)
    
    print(f"\n{'='*70}")
    print("MESH EXTRACTION COMPLETE")
    print(f"{'='*70}")
    print(f"\nOutput files:")
    print(f"  Combined mesh: {output_path}")
    if args.export_individual:
        print(f"  Individual parts: {individual_dir}/")
    if args.visualize:
        print(f"  Visualization: {viz_path}")
    print(f"\n{'='*70}\n")


if __name__ == '__main__':
    main()
