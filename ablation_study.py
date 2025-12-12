"""Ablation study runner for ConvexNet models.

Runs multiple training configurations (convexes, planes, temperature) across the 5 objects.
Supports dry-run mode to list planned experiments and a --device and --save-model flag.

The script tries to import the training entrypoints from `train_convex.py` (train_convex_model,
evaluate_model). If import fails (for example relative imports), it falls back to launching
`train_convex.py` via subprocess for each run.
"""

import argparse
import itertools
import json
import os
import sys
from datetime import datetime

from utils.defaults import MODELS

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

try:
    # Prefer direct function import so we can run multiple experiments in-process
    from train_convex import train_convex_model, evaluate_model
    IN_PROCESS = True
except Exception:
    IN_PROCESS = False


OBJECTS = MODELS  # ['dog', 'hand', 'pot', 'rod', 'sofa']

# Quality sweep pairs (convexes, planes)
QUALITY_SWEEP = [(4, 6), (16, 15), (32, 25), (64, 25), (128, 50)]

# Planes to sweep independently
PLANES_SWEEP = [6, 15, 25, 50]

# Convexes to sweep independently
CONVEXES_SWEEP = [4, 16, 32, 64, 128]


def make_run_name(obj, k, h, iters, temp):
    tstamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{obj}_K{k}_H{h}_I{iters}_T{temp}_{tstamp}"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def run_in_process(obj, k, h, iters, temp, batch_size, lr, device, save_model, ablation_dir):
    # Load data
    import numpy as np
    from utils.defaults import DATA_DIR

    filepath = os.path.join(DATA_DIR, obj, "points_occupancy.npz")
    data = np.load(filepath)
    points = data["points"]
    occupancy = data["occupancy"]

    # Train
    model, losses = train_convex_model(
        points,
        occupancy,
        K=k,
        H=h,
        num_iterations=iters,
        temperature=temp,
        batch_size=batch_size,
        lr=lr,
        device=device,
    )

    # Evaluate
    metrics = evaluate_model(model, points, occupancy, device=device)

    # Save artifacts (use the provided ablation folder)
    save_dir = ensure_dir(os.path.join(ablation_dir, obj))
    run_name = make_run_name(obj, k, h, iters, temp)
    metrics_path = os.path.join(save_dir, f"{run_name}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({
            "object": obj,
            "training_config": {
                "num_convexes": k,
                "num_planes": h,
                "num_iterations": iters,
                "temperature": temp,
                "batch_size": batch_size,
                "learning_rate": lr,
                "device": device,
            },
            "final_metrics": metrics,
            "training_losses": losses,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)

    model_path = None
    if save_model:
        model_path = os.path.join(save_dir, f"{run_name}.pth")
        import torch
        torch.save(model.state_dict(), model_path)

    # Return structured info so caller can build summary CSV
    return metrics, losses, metrics_path, model_path


def run_subprocess(obj, k, h, iters, temp, batch_size, lr, device, save_model, ablation_dir):
    """Fallback: call train_convex.py as a subprocess and rely on its saving behavior."""
    import subprocess

    cmd = [sys.executable, "train_convex.py", "--object", obj,
           "--num-convexes", str(k), "--num-planes", str(h),
           "--num-iterations", str(iters), "--temp", str(temp),
           "--batch-size", str(batch_size), "--learning-rate", str(lr)]
    if device:
        cmd += ["--device", device]
    # Ensure ablation save directory exists and instruct train_convex to save there
    save_dir = ensure_dir(os.path.join(ablation_dir, obj))
    run_name = make_run_name(obj, k, h, iters, temp)
    model_save_path = os.path.join(save_dir, f"{run_name}.pth")
    # train_convex accepts --save-path to override model save location
    cmd += ["--save-path", model_save_path]

    subprocess.run(cmd, check=True)

    # The metrics file will be next to the model_save_path with suffix _metrics.json
    metrics_path = model_save_path.replace('.pth', '_metrics.json')

    metrics = None
    losses = None
    if metrics_path:
        try:
            with open(metrics_path, 'r') as f:
                data = json.load(f)
                # support different key names
                metrics = data.get('final_metrics') or data.get('metrics') or data.get('final_metrics')
                losses = data.get('training_losses') or data.get('losses')
        except Exception:
            metrics = None

    return metrics, losses, metrics_path, model_save_path


def build_experiment_list():
    experiments = []

    # 1) Quality sweep (convexes, planes)
    for k, h in QUALITY_SWEEP:
        experiments.append((k, h))

    # 2) Planes sweep with 16 convexes fixed
    for h in PLANES_SWEEP:
        experiments.append((16, h))

    # 3) Convexes sweep with 25 planes fixed
    for k in CONVEXES_SWEEP:
        experiments.append((k, 25))

    # Remove duplicates while preserving order
    seen = set()
    unique = []
    for k, h in experiments:
        if (k, h) not in seen:
            seen.add((k, h))
            unique.append((k, h))

    return unique


def main():
    parser = argparse.ArgumentParser(description="Run ablation study for ConvexNet models")
    parser.add_argument('--objects', nargs='*', default=OBJECTS,
                        help='Which objects to run (default: all 8 objects)')
    parser.add_argument('--object', type=str, default=None, choices=OBJECTS,
                        help='Single object to run (overrides --objects)')
    parser.add_argument('--fixed-k', type=int, default=None,
                        help='Fix number of convexes for a temperature sweep (requires single object)')
    parser.add_argument('--fixed-h', type=int, default=None,
                        help='Fix number of planes per convex for a temperature sweep (requires single object)')
    parser.add_argument('--iterations', type=int, default=5000,
                        help='Training iterations per run')
    parser.add_argument('--batch-size', type=int, default=8192)
    parser.add_argument('--learning-rate', type=float, default=3e-3)
    parser.add_argument('--ablation-dir', type=str, default=os.path.join('ablation_models'),
                        help='Directory to save ablation models and metrics (default: ablation_models/)')
    parser.add_argument('--temp', type=float, default=1.0,
                        help='Temperature for training (applies to all runs unless --temp-list given)')
    parser.add_argument('--temp-list', nargs='*', type=float,
                        help='Optional list of temperatures to sweep (overrides single --temp)')
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], default=None,
                        help='Device to use (auto-detect if not set)')
    parser.add_argument('--save-model', action='store_true',
                        help='Save model state dict for each run (can be large)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Only print the planned experiments, do not run training')
    parser.add_argument('--in-process', action='store_true',
                        help='Force running training in-process using imported functions (if available)')

    args = parser.parse_args()

    # Temperatures
    temps = args.temp_list if args.temp_list else [args.temp]

    device = args.device
    if device is None:
        # auto-detect
        try:
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        except Exception:
            device = 'cpu'

    # Construct planned runs. Support a special mode: if the user specifies
    # --object (single object) together with --fixed-k and --fixed-h, then
    # build runs that sweep only temperatures for that fixed (K, H).
    planned_runs = []

    # Determine target objects list (single-object overrides --objects)
    if args.object:
        target_objects = [args.object]
    else:
        target_objects = args.objects

    if args.fixed_k is not None and args.fixed_h is not None:
        # Require a single object for fixed-K/H temperature sweep
        if len(target_objects) != 1:
            print("Warning: --fixed-k/--fixed-h require a single object. Using the first object from the list.")
        obj = target_objects[0]
        for t in temps:
            planned_runs.append({'object': obj, 'K': args.fixed_k, 'H': args.fixed_h, 'iters': args.iterations, 'temp': t})
    else:
        experiments = build_experiment_list()
        for obj in target_objects:
            for (k, h) in experiments:
                for t in temps:
                    planned_runs.append({'object': obj, 'K': k, 'H': h, 'iters': args.iterations, 'temp': t})

    if args.dry_run:
        print("Planned experiments:")
        for r in planned_runs:
            print(f"  {r['object']} | K={r['K']} H={r['H']} I={r['iters']} T={r['temp']}")
        return

    print(f"Starting ablation: {len(planned_runs)} runs")

    # Decide whether to run in-process
    use_in_process = IN_PROCESS and args.in_process
    if IN_PROCESS and not args.in_process:
        print("Note: training functions are importable. Use --in-process to run in-process and avoid subprocess overhead.")

    # Path to summary CSV for easy plotting/analysis
    summary_csv = os.path.join('ablation_models', 'ablation_summary.csv')

    def append_summary_row(summary_path, row):
        import csv
        header = [
            'timestamp', 'run_name', 'object', 'num_convexes', 'num_planes', 'num_iterations', 'temperature',
            'batch_size', 'learning_rate', 'device', 'save_model',
            'accuracy', 'iou', 'precision', 'recall',
            'final_total_loss', 'final_reconstruction_loss', 'final_uniqueness_loss', 'final_compactness_loss',
            'offset_min', 'offset_max', 'offset_mean', 'offset_std',
            # surface accuracy metrics
            # keep metrics_path and model_path before surface metrics as requested
            'metrics_path', 'model_path', 'our_chamfer', 'baseline_chamfer', 'chamfer_improvement'
        ]
        # Ensure dir
        ensure_dir(os.path.dirname(summary_path) or '.')
        write_header = not os.path.exists(summary_path)
        with open(summary_path, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=header)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


    def compute_surface_accuracy(object_name: str, model_path: str, num_convexes: int = None, num_planes: int = None, device: str = None):
        """Compute surface accuracy (chamfer distances) for our ConvexNet model and SphereNet baseline.

        Returns a dict with keys: 'our_chamfer', 'baseline_chamfer', 'chamfer_improvement'.
        On error or missing model files returns None.
        """
        try:
            # local imports to avoid overhead if function not used
            import os
            import numpy as np
            import torch
            import trimesh

            from utils import evaluation_utils
            from utils.convex import ConvexPrimitives
            from utils.defaults import SPHERENET_MODELS_DIR, ORIGNAL_MODELS_DIR, DATA_DIR
            from utils.spherenet import SphereNet
            from evaluate_all_shapes import SphereNetWrapper

            if device is None:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'

            if not os.path.exists(model_path):
                # model not present; cannot compute surface accuracy
                return None

            # Load ground truth points and occupancy
            data_location = os.path.join(DATA_DIR, object_name, "points_occupancy.npz")
            data = np.load(data_location)
            points = data['points']
            occupancy = data['occupancy']

            # Build and load our convex model if sizes provided
            if num_convexes is None or num_planes is None:
                # try to infer from filename (best-effort), else raise
                # expected pattern: <object>_K{K}_H{H}_I... or similar in model_path
                try:
                    fname = os.path.basename(model_path)
                    # look for K<num> and H<num>
                    import re
                    k_match = re.search(r'_K(\d+)_', fname)
                    h_match = re.search(r'_H(\d+)_', fname)
                    if k_match:
                        num_convexes = int(k_match.group(1))
                    if h_match:
                        num_planes = int(h_match.group(1))
                except Exception:
                    pass

            if num_convexes is None or num_planes is None:
                # cannot proceed without model shape
                return None

            convex_model = ConvexPrimitives(K=int(num_convexes), H=int(num_planes))
            state = torch.load(model_path, map_location=device)
            # handle cases where the saved file is state_dict or wrapped
            try:
                convex_model.load_state_dict(state)
            except Exception:
                # maybe state contains a top-level dict
                if isinstance(state, dict) and 'model_state_dict' in state:
                    convex_model.load_state_dict(state['model_state_dict'])
                else:
                    # try to pass the full object if saved differently
                    try:
                        convex_model = state
                    except Exception:
                        pass

            convex_model = convex_model.to(device)
            convex_model.eval()

            # Load SphereNet baseline and wrap with surface points
            sphere_model_name = f"256_256_model.pth"
            spherenet_model_location = os.path.join(SPHERENET_MODELS_DIR, object_name, sphere_model_name)

            # Load surface points for SphereNet wrapper (used only if base model available)
            surface_points_path = os.path.join(ORIGNAL_MODELS_DIR, object_name, 'surface_points.ply')
            pcd_model = None
            surface_points = None
            try:
                pcd_model = trimesh.load(surface_points_path)
                surface_points = torch.from_numpy(pcd_model.vertices).float()
            except Exception:
                # If surface points are missing, we'll still attempt our model evaluation below
                surface_points = None

            # Evaluate our model first (always required)
            our_metrics = evaluation_utils.evaluate_model_comprehensive(convex_model, points, occupancy, device=device)
            our_ch = our_metrics.get('chamfer_distance') if our_metrics else None

            # Try to load and evaluate SphereNet baseline; if unavailable or fails, skip baseline
            base_ch = None
            try:
                if os.path.exists(spherenet_model_location) and surface_points is not None:
                    spherenet_model = SphereNet(num_spheres=256)
                    s_state = torch.load(spherenet_model_location, map_location=device)
                    try:
                        spherenet_model.load_state_dict(s_state['model_state_dict'])
                    except Exception:
                        try:
                            spherenet_model.load_state_dict(s_state)
                        except Exception:
                            # couldn't load state dict; skip baseline
                            spherenet_model = None
                    if spherenet_model is not None:
                        spherenet_model = spherenet_model.to(device)
                        spherenet_model.eval()
                        wrapped_model = SphereNetWrapper(spherenet_model, surface_points.to(device))
                        wrapped_model = wrapped_model.to(device)
                        wrapped_model.eval()
                        baseline_metrics = evaluation_utils.evaluate_sdf_model(wrapped_model, points, occupancy, device=device)
                        base_ch = baseline_metrics.get('chamfer_distance') if baseline_metrics else None
            except Exception:
                # any failure evaluating baseline should not prevent returning our results
                base_ch = None

            # Build return dict: always include our_chamfer if available; baseline fields may be None
            result = {}
            if our_ch is not None:
                result['our_chamfer'] = float(our_ch)
            else:
                # cannot compute our chamfer -> give up
                return None

            result['baseline_chamfer'] = float(base_ch) if base_ch is not None else None
            result['chamfer_improvement'] = (float(base_ch - our_ch) if (base_ch is not None) else None)
            return result

        except Exception as e:
            print(f"compute_surface_accuracy error for {model_path}: {e}")
            return None

    for idx, run in enumerate(planned_runs, 1):
        print(f"\n[{idx}/{len(planned_runs)}] Running: {run['object']} K={run['K']} H={run['H']} T={run['temp']}")
        try:
            if use_in_process:
                metrics, losses, metrics_path, model_path = run_in_process(run['object'], run['K'], run['H'], run['iters'], run['temp'], args.batch_size, args.learning_rate, device, args.save_model, args.ablation_dir)
            else:
                metrics, losses, metrics_path, model_path = run_subprocess(run['object'], run['K'], run['H'], run['iters'], run['temp'], args.batch_size, args.learning_rate, device, args.save_model, args.ablation_dir)

            print(f"  Metrics saved: {metrics_path}")
            if model_path:
                print(f"  Model saved: {model_path}")

            # Build a single-row summary for CSV
            row = {
                'timestamp': datetime.now().isoformat(),
                'run_name': f"{run['object']}_K{run['K']}_H{run['H']}_I{run['iters']}_T{run['temp']}",
                'object': run['object'],
                'num_convexes': run['K'],
                'num_planes': run['H'],
                'num_iterations': run['iters'],
                'temperature': run['temp'],
                'batch_size': args.batch_size,
                'learning_rate': args.learning_rate,
                'device': device,
                'save_model': bool(model_path),
                'accuracy': None,
                'iou': None,
                'precision': None,
                'recall': None,
                'final_total_loss': None,
                'final_reconstruction_loss': None,
                'final_uniqueness_loss': None,
                'final_compactness_loss': None,
                'offset_min': None,
                'offset_max': None,
                'offset_mean': None,
                'offset_std': None,
                'metrics_path': metrics_path,
                'model_path': model_path,
                'our_chamfer': None,
                'baseline_chamfer': None,
                'chamfer_improvement': None
            }

            # Extract standard metrics if available
            if metrics and isinstance(metrics, dict):
                row['accuracy'] = metrics.get('accuracy')
                row['iou'] = metrics.get('iou')
                row['precision'] = metrics.get('precision')
                row['recall'] = metrics.get('recall')

            # Extract losses (final values) if available
            if losses and isinstance(losses, dict):
                try:
                    row['final_total_loss'] = losses.get('total')[-1] if losses.get('total') else None
                except Exception:
                    row['final_total_loss'] = None
                row['final_reconstruction_loss'] = (losses.get('reconstruction')[-1] if losses.get('reconstruction') else None)
                row['final_uniqueness_loss'] = (losses.get('uniqueness')[-1] if losses.get('uniqueness') else None)
                row['final_compactness_loss'] = (losses.get('compactness')[-1] if losses.get('compactness') else None)

            # If metrics JSON has model statistics, try to extract them
            if metrics_path and os.path.exists(metrics_path):
                try:
                    with open(metrics_path, 'r') as mf:
                        data = json.load(mf)
                        model_stats = data.get('model_statistics') or data.get('model_stats') or data.get('model_statistics')
                        if model_stats and isinstance(model_stats, dict):
                            row['offset_min'] = model_stats.get('offset_min')
                            row['offset_max'] = model_stats.get('offset_max')
                            row['offset_mean'] = model_stats.get('offset_mean')
                            row['offset_std'] = model_stats.get('offset_std')
                except Exception:
                    # ignore extraction errors
                    pass

            # Compute surface accuracy (chamfer) from models if model_path exists
            try:
                if model_path and os.path.exists(model_path):
                    surf = compute_surface_accuracy(row['object'], model_path, num_convexes=row['num_convexes'], num_planes=row['num_planes'], device=device)
                    if surf:
                        row['our_chamfer'] = surf.get('our_chamfer')
                        row['baseline_chamfer'] = surf.get('baseline_chamfer')
                        row['chamfer_improvement'] = surf.get('chamfer_improvement')
            except Exception:
                # do not fail the whole run if surface accuracy fails
                pass

            append_summary_row(summary_csv, row)

        except KeyboardInterrupt:
            print("\nAborted by user")
            break
        except Exception as e:
            print(f"  Error during run: {e}")
            # continue with next run


if __name__ == '__main__':
    main()
