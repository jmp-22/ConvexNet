# evaluate_all_shapes.py

import torch
import numpy as np
import os
import argparse
import trimesh
import utils.evaluation_utils as evaluation_utils
from utils.convex import ConvexPrimitives
from utils.spherenet import SphereNet  # You need to import their code
from utils.defaults import (DOG, HAND, POT, ROD, SOFA,
                            ORIGNAL_MODELS_DIR, DATA_DIR, CONVEX_MODELS_DIR, SPHERENET_MODELS_DIR,
                            NUM_CONVEXES, PLANES_PER_CONVEX, NUM_ITERATIONS,
                            NUM_SPHERES, SPHERENET_NUM_EPOCHS)


class SphereNetWrapper(torch.nn.Module):
    """Wrapper for SphereNet that handles surface points during evaluation."""
    
    def __init__(self, spherenet_model, surface_points):
        super().__init__()
        self.spherenet = spherenet_model
        self.surface_points = surface_points
        self.sphere_params = None
        
    def forward(self, query_points):
        """Forward pass that provides surface points to SphereNet."""
        # SphereNet expects surface_points in shape [1, 3, N]
        surface_batch = self.surface_points.unsqueeze(0).transpose(2, 1)
        sphere_sdf, sphere_params = self.spherenet(surface_batch, query_points)
        # Apply bsmin to get final SDF (minimum over all spheres)
        from utils.spherenet import bsmin
        sphere_sdf = bsmin(sphere_sdf, dim=-1)

        self.sphere_params = sphere_params

        return sphere_sdf


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Evaluate ConvexNet and SphereNet models on all shapes')
    
    # ConvexNet parameters
    parser.add_argument('--num-convexes', type=int, default=NUM_CONVEXES,
                        help='Number of convex primitives (default: 16)')
    parser.add_argument('--num-planes', type=int, default=PLANES_PER_CONVEX,
                        help='Number of planes per convex (default: 15)')
    parser.add_argument('--convex-epochs', type=int, default=NUM_ITERATIONS,
                        help='Number of epochs used for convex training (default: 2500)')
    
    # SphereNet parameters
    parser.add_argument('--num-spheres', type=int, default=NUM_SPHERES,
                        help='Number of sphere primitives (default: 256)')
    parser.add_argument('--sphere-epochs', type=int, default=SPHERENET_NUM_EPOCHS,
                        help='Number of epochs used for sphere training (default: 256)')
    
    # General parameters
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cuda', 'cpu'],
                        help='Device to use for evaluation (default: cpu)')
    parser.add_argument('--output-file', type=str, default='evaluation_results.json',
                        help='Output JSON file for results (default: evaluation_results.json)')
    parser.add_argument('--csv-file', type=str, default='convexnet_vs_spherenet.csv',
                        help='Output CSV file for comparison table (default: convexnet_vs_spherenet.csv)')
    
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print("EVALUATION CONFIGURATION")
    print(f"{'='*70}")
    print("ConvexNet:")
    print(f"  Number of convexes: {args.num_convexes}")
    print(f"  Number of planes: {args.num_planes}")
    print(f"  Training epochs: {args.convex_epochs}")
    print("\nSphereNet:")
    print(f"  Number of spheres: {args.num_spheres}")
    print(f"  Training epochs: {args.sphere_epochs}")
    print("\nGeneral:")
    print(f"  Device: {args.device}")
    print(f"  Output file: {args.output_file}")
    print(f"  CSV file: {args.csv_file}")
    print(f"{'='*70}\n")
    
    shapes = [DOG, HAND, POT, ROD, SOFA]
    results = {}
    
    for shape_name in shapes:
        print(f"\n{'='*70}")
        print(f"EVALUATING SHAPE: {shape_name.upper()}")
        print(f"{'='*70}")
        
        data_location = os.path.join(DATA_DIR, shape_name, "points_occupancy.npz")
        # Load ground truth data
        data = np.load(data_location)
        points = data['points']
        occupancy = data['occupancy']
        
        # Load surface points for the shape
        surface_points_path = os.path.join(ORIGNAL_MODELS_DIR, shape_name, 'surface_points.ply')
        pcd_model = trimesh.load(surface_points_path)
        surface_points = torch.from_numpy(pcd_model.vertices).float()
        
        # Load YOUR model
        convex_model_name = f"{args.num_convexes}_{args.num_planes}_{args.convex_epochs}.pth"
        models_location = os.path.join(CONVEX_MODELS_DIR, shape_name, convex_model_name)
        
        if not os.path.exists(models_location):
            print(f"WARNING: ConvexNet model not found at {models_location}")
            print(f"Skipping ConvexNet evaluation for {shape_name}")
            convex_model = None
        else:
            convex_model = ConvexPrimitives(K=args.num_convexes, H=args.num_planes)
            convex_model.load_state_dict(
                torch.load(models_location)
            )
            convex_model = convex_model.to(args.device)
            convex_model.eval()
        
        # Load SPHERENET baseline
        sphere_model_name = f"{args.num_spheres}_{args.sphere_epochs}_model.pth"
        spherenet_model_location = os.path.join(SPHERENET_MODELS_DIR, shape_name, sphere_model_name)
        
        if not os.path.exists(spherenet_model_location):
            print(f"WARNING: SphereNet model not found at {spherenet_model_location}")
            print(f"Skipping SphereNet evaluation for {shape_name}")
            spherenet_model = None
        else:
            spherenet_model = SphereNet(num_spheres=args.num_spheres)
            spherenet_model.load_state_dict(
                torch.load(spherenet_model_location)['model_state_dict']
            )
            spherenet_model = spherenet_model.to(args.device)
            spherenet_model.eval()
            
            # Wrap SphereNet with surface points
            wrapped_model = SphereNetWrapper(spherenet_model, surface_points.to(args.device))
            wrapped_model = wrapped_model.to(args.device)
            wrapped_model.eval()
        
        # Evaluate both
        our_metrics = {}
        if convex_model is not None:
            print("\n--- Evaluating ConvexNet (Ours) ---")
            our_metrics = evaluation_utils.evaluate_model_comprehensive(
                convex_model, points, occupancy, device=args.device
            )
        
        baseline_metrics = {}
        if spherenet_model is not None:
            print("\n--- Evaluating SphereNet (Baseline) ---")
            baseline_metrics = evaluation_utils.evaluate_sdf_model(
                wrapped_model, points, occupancy, device=args.device
            )
        
        # Store results
        results[shape_name] = {
            'ours': our_metrics,
            'baseline': baseline_metrics
        }
    
    # Create comparison table
    print("\n" + "="*70)
    print("FINAL COMPARISON TABLE")
    print("="*70)
    df = evaluation_utils.create_comparison_table(results, args.csv_file)
    import pprint
    pprint.pprint(results)
    
    # save results as json
    import json 
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n{'='*70}")
    print(f"Results saved to:")
    print(f"  JSON: {args.output_file}")
    print(f"  CSV:  {args.csv_file}")
    print(f"{'='*70}\n")
    
    return results

if __name__ == '__main__':
    results = main()