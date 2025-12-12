# evaluate_all_shapes.py
"""
Evaluate ConvexNet (from ablation study) vs SphereNet (baseline) on all shapes.

This script loads the best ConvexNet models from ablation_models/ablation_top_models_with_unseen.csv
and compares them against their SphereNet equivalents.
"""

import torch
import numpy as np
import os
import argparse
import trimesh
import pandas as pd
import json
import pprint
import utils.evaluation_utils as evaluation_utils
from utils.convex import ConvexPrimitives
from utils.spherenet import SphereNet
from utils.defaults import (ORIGNAL_MODELS_DIR, DATA_DIR, SPHERENET_MODELS_DIR,
                            NUM_SPHERES, SPHERENET_NUM_EPOCHS, MODELS)

# Path to ablation top models CSV
ABLATION_TOP_MODELS_CSV = 'ablation_models/ablation_top_models_with_unseen.csv'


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


def load_ablation_models_config(csv_path):
    """
    Load the best model configurations from ablation study CSV.
    
    Returns:
        dict: Mapping from shape_name to model config dict with keys:
              - model_path, num_convexes, num_planes, num_iterations, temperature
    """
    df = pd.read_csv(csv_path)
    
    configs = {}
    for _, row in df.iterrows():
        shape_name = row['object']
        configs[shape_name] = {
            'model_path': row['model_path'],
            'num_convexes': int(row['num_convexes']),
            'num_planes': int(row['num_planes']),
            'num_iterations': int(row['num_iterations']),
            'temperature': float(row['temperature']),
            'run_name': row['run_name'],
            # Store ablation metrics for reference
            'ablation_accuracy': row['accuracy'],
            'ablation_iou': row['iou'],
        }
    
    return configs


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Evaluate ConvexNet (ablation best) vs SphereNet on all shapes'
    )
    
    # Ablation model configuration
    parser.add_argument('--ablation-csv', type=str, default=ABLATION_TOP_MODELS_CSV,
                        help=f'Path to ablation top models CSV (default: {ABLATION_TOP_MODELS_CSV})')
    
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
    
    # Load ablation model configurations
    print(f"\n{'='*70}")
    print("LOADING ABLATION MODEL CONFIGURATIONS")
    print(f"{'='*70}")
    print(f"Reading from: {args.ablation_csv}")
    
    if not os.path.exists(args.ablation_csv):
        print(f"ERROR: Ablation CSV not found at {args.ablation_csv}")
        return None
    
    ablation_configs = load_ablation_models_config(args.ablation_csv)
    
    print(f"\nFound {len(ablation_configs)} models to evaluate:")
    for shape, config in ablation_configs.items():
        print(f"  {shape}: K={config['num_convexes']}, H={config['num_planes']}, "
              f"iters={config['num_iterations']}, temp={config['temperature']}")
    
    print(f"\n{'='*70}")
    print("EVALUATION CONFIGURATION")
    print(f"{'='*70}")
    print("ConvexNet: Using best models from ablation study")
    print("\nSphereNet:")
    print(f"  Number of spheres: {args.num_spheres}")
    print(f"  Training epochs: {args.sphere_epochs}")
    print("\nGeneral:")
    print(f"  Device: {args.device}")
    print(f"  Output file: {args.output_file}")
    print(f"  CSV file: {args.csv_file}")
    print(f"{'='*70}\n")
    
    # Get shapes from ablation configs
    shapes = list(ablation_configs.keys())
    results = {}
    
    for shape_name in shapes:
        print(f"\n{'='*70}")
        print(f"EVALUATING SHAPE: {shape_name.upper()}")
        print(f"{'='*70}")
        
        config = ablation_configs[shape_name]
        print(f"ConvexNet config: K={config['num_convexes']}, H={config['num_planes']}, "
              f"iters={config['num_iterations']}, temp={config['temperature']}")
        
        # Load ground truth data
        data_location = os.path.join(DATA_DIR, shape_name, "points_occupancy.npz")
        data = np.load(data_location)
        points = data['points']
        occupancy = data['occupancy']
        
        # Load surface points for the shape
        surface_points_path = os.path.join(ORIGNAL_MODELS_DIR, shape_name, 'surface_points.ply')
        pcd_model = trimesh.load(surface_points_path)
        surface_points = torch.from_numpy(pcd_model.vertices).float()
        
        # Load ConvexNet model from ablation study
        convex_model_path = config['model_path']
        
        if not os.path.exists(convex_model_path):
            print(f"WARNING: ConvexNet model not found at {convex_model_path}")
            print(f"Skipping ConvexNet evaluation for {shape_name}")
            convex_model = None
        else:
            convex_model = ConvexPrimitives(
                K=config['num_convexes'], 
                H=config['num_planes'],
                temperature=config['temperature']
            )
            convex_model.load_state_dict(torch.load(convex_model_path, weights_only=True))
            convex_model = convex_model.to(args.device)
            convex_model.eval()
            print(f"Loaded ConvexNet from: {convex_model_path}")
        
        # Load SphereNet baseline
        sphere_model_name = f"{args.num_spheres}_{args.sphere_epochs}_model.pth"
        spherenet_model_location = os.path.join(SPHERENET_MODELS_DIR, shape_name, sphere_model_name)
        
        if not os.path.exists(spherenet_model_location):
            print(f"WARNING: SphereNet model not found at {spherenet_model_location}")
            print(f"Skipping SphereNet evaluation for {shape_name}")
            spherenet_model = None
            wrapped_model = None
        else:
            spherenet_model = SphereNet(num_spheres=args.num_spheres)
            spherenet_model.load_state_dict(
                torch.load(spherenet_model_location, weights_only=True)['model_state_dict']
            )
            spherenet_model = spherenet_model.to(args.device)
            spherenet_model.eval()
            
            # Wrap SphereNet with surface points
            wrapped_model = SphereNetWrapper(spherenet_model, surface_points.to(args.device))
            wrapped_model = wrapped_model.to(args.device)
            wrapped_model.eval()
            print(f"Loaded SphereNet from: {spherenet_model_location}")
        
        # Evaluate both models
        our_metrics = {}
        if convex_model is not None:
            print("\n--- Evaluating ConvexNet (Ours) ---")
            our_metrics = evaluation_utils.evaluate_model_comprehensive(
                convex_model, points, occupancy, device=args.device
            )
            # Add model config to metrics
            our_metrics['config'] = {
                'num_convexes': config['num_convexes'],
                'num_planes': config['num_planes'],
                'num_iterations': config['num_iterations'],
                'temperature': config['temperature'],
                'model_path': config['model_path'],
            }
        
        baseline_metrics = {}
        if spherenet_model is not None:
            print("\n--- Evaluating SphereNet (Baseline) ---")
            baseline_metrics = evaluation_utils.evaluate_sdf_model(
                wrapped_model, points, occupancy, device=args.device
            )
            # Add model config to metrics
            baseline_metrics['config'] = {
                'num_spheres': args.num_spheres,
                'num_epochs': args.sphere_epochs,
                'model_path': spherenet_model_location,
            }
        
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
    pprint.pprint(results)
    
    # Save results as JSON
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