# evaluate_all_shapes.py

import torch
import numpy as np
import pandas as pd
import os
import trimesh
import evaluation_utils
# from training import ConvexPrimitives
from train_baseline import SphereNet  # You need to import their code


class SphereNetWrapper(torch.nn.Module):
    """Wrapper for SphereNet that handles surface points during evaluation."""
    
    def __init__(self, spherenet_model, surface_points):
        super().__init__()
        self.spherenet = spherenet_model
        self.surface_points = surface_points
        
    def forward(self, query_points):
        """Forward pass that provides surface points to SphereNet."""
        # SphereNet expects surface_points in shape [1, 3, N]
        surface_batch = self.surface_points.unsqueeze(0).transpose(2, 1)
        sphere_sdf, _ = self.spherenet(surface_batch, query_points)
        # Apply bsmin to get final SDF (minimum over all spheres)
        from spherenet import bsmin
        sphere_sdf = bsmin(sphere_sdf, dim=-1)
        return sphere_sdf


def main():
    shapes = ['dog', 'hand', 'pot', 'sofa', 'rod']
    results = {}
    
    for shape_name in shapes:
        print(f"\n{'='*70}")
        print(f"EVALUATING SHAPE: {shape_name.upper()}")
        print(f"{'='*70}")
        
        data_location = os.path.join('preprocessed_data', f"{shape_name}_points_occupancy.npz")
        # Load ground truth data
        data = np.load(data_location)
        points = data['points']
        occupancy = data['occupancy']
        
        # Load surface points for the shape
        surface_points_path = os.path.join('original_models', shape_name, 'surface_points.ply')
        pcd_model = trimesh.load(surface_points_path)
        surface_points = torch.from_numpy(pcd_model.vertices).float()
        
        # # Load YOUR model
        # convex_model = ConvexPrimitives(K=16, H=25)
        # convex_model.load_state_dict(
        #     torch.load(f'models/{shape_name}_convex.pth')
        # )
        # convex_model = convex_model.to('cuda')
        # convex_model.eval()
        
        # Load SPHERENET baseline
        spherenet_model_location = os.path.join('spherenet_models', shape_name, 'spherenet_64.pth')
        spherenet_model = SphereNet(num_spheres=64)  # Adjust params
        spherenet_model.load_state_dict(
            torch.load(spherenet_model_location)['model_state_dict']
        )
        spherenet_model = spherenet_model.to('cpu')
        spherenet_model.eval()
        
        # Wrap SphereNet with surface points
        wrapped_model = SphereNetWrapper(spherenet_model, surface_points)
        wrapped_model = wrapped_model.to('cpu')
        wrapped_model.eval()
        
        # Evaluate both
        # print("\n--- Evaluating ConvexNet (Ours) ---")
        # our_metrics = evaluation_utils.evaluate_model_comprehensive(
        #     convex_model, points, occupancy, device='cuda'
        # )
        
        print("\n--- Evaluating SphereNet (Baseline) ---")
        baseline_metrics = evaluation_utils.evaluate_sdf_model(
            wrapped_model, points, occupancy, device='cpu'
        )
        
        # Store results
        results[shape_name] = {
            'ours': {}, # replace with our_metrics
            'baseline': baseline_metrics
        }
    
    # Create comparison table
    # print("\n" + "="*70)
    # print("FINAL COMPARISON TABLE")
    # print("="*70)
    # df = evaluation_utils.create_comparison_table(results, 'convexnet_vs_spherenet.csv')
    import pprint
    pprint.pprint(results)
    
    # save results as json
    import json 
    with open('evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    return results

if __name__ == '__main__':
    results = main()