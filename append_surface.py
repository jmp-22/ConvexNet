import numpy as np
import pandas as pd
import os # Useful for path manipulation

import torch
import trimesh

from evaluate_all_shapes import SphereNetWrapper
from utils import evaluation_utils
from utils.convex import ConvexPrimitives
from utils.defaults import SPHERENET_MODELS_DIR, ORIGNAL_MODELS_DIR, DATA_DIR
from utils.spherenet import SphereNet


# Replace this with your actual model loading and processing logic
def process_model_and_get_data(num_convexes, num_planes, object, model_path):
    """
    Loads the model from the path, performs processing, and returns a result.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not os.path.exists(model_path):
        print(f"Warning: Model not found at {model_path}. Skipping.")
        return None  # Return a placeholder for missing files

    try:
        data_location = os.path.join(DATA_DIR, object, "points_occupancy.npz")
        # Load ground truth data
        data = np.load(data_location)
        points = data['points']
        occupancy = data['occupancy']

        convex_model = ConvexPrimitives(K=num_convexes, H=num_planes)
        convex_model.load_state_dict(
            torch.load(model_path)
        )
        convex_model = convex_model.to(device)
        convex_model.eval()

        sphere_model_name = f"256_256_model.pth"
        spherenet_model_location = os.path.join(SPHERENET_MODELS_DIR, object, sphere_model_name)

        surface_points_path = os.path.join(ORIGNAL_MODELS_DIR, object, 'surface_points.ply')
        pcd_model = trimesh.load(surface_points_path)
        surface_points = torch.from_numpy(pcd_model.vertices).float()

        spherenet_model = SphereNet(num_spheres=256)
        spherenet_model.load_state_dict(
            torch.load(spherenet_model_location)['model_state_dict']
        )
        spherenet_model = spherenet_model.to(device)
        spherenet_model.eval()

        # Wrap SphereNet with surface points
        wrapped_model = SphereNetWrapper(spherenet_model, surface_points.to(device))
        wrapped_model = wrapped_model.to(device)
        wrapped_model.eval()

        our_metrics = {}
        if convex_model is not None:
            print("\n--- Evaluating ConvexNet (Ours) ---")
            our_metrics = evaluation_utils.evaluate_model_comprehensive(
                convex_model, points, occupancy, device=device
            )

        baseline_metrics = {}
        if spherenet_model is not None:
            print("\n--- Evaluating SphereNet (Baseline) ---")
            baseline_metrics = evaluation_utils.evaluate_sdf_model(
                wrapped_model, points, occupancy, device=device
            )

        result = baseline_metrics['chamfer_distance'] - our_metrics['chamfer_distance']


        return {
            'our_chamfer': our_metrics['chamfer_distance'],
            'baseline_chamfer': baseline_metrics['chamfer_distance'],
            'chamfer_improvement': result
        }

    except Exception as e:
        print(f"Error processing model at {model_path}: {e}")
        return None  # Handle errors gracefully


def main():
    INPUT_FILE = 'ablation_models/ablation_summary.csv'
    OUTPUT_FILE = 'ablation_models/abalation_with_surface.csv'

    # 1. Read the CSV file
    df = pd.read_csv(INPUT_FILE)

    # 2. Filter for only the first line (row) for testing
    # .head(1) gets the first row, and .copy() avoids a potential pandas warning

    df[['our_chamfer', 'baseline_chamfer', 'chamfer_improvement']] = df.apply(
        lambda row: process_model_and_get_data(row['num_convexes'], row['num_planes'], row['object'], row['model_path']),
        axis=1,
        result_type='expand'
    )

    # 4. Save the resulting DataFrame to a new file
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Test data processed and saved to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()