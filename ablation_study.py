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

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

try:
    # Prefer direct function import so we can run multiple experiments in-process
    from train_convex import train_convex_model, evaluate_model
    IN_PROCESS = True
except Exception:
    IN_PROCESS = False


OBJECTS = ["dog", "hand", "pot", "rod", "sofa"]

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
                        help='Which objects to run (default: all 5)')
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
            'metrics_path', 'model_path'
        ]
        # Ensure dir
        ensure_dir(os.path.dirname(summary_path) or '.')
        write_header = not os.path.exists(summary_path)
        with open(summary_path, 'a', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=header)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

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

            append_summary_row(summary_csv, row)

        except KeyboardInterrupt:
            print("\nAborted by user")
            break
        except Exception as e:
            print(f"  Error during run: {e}")
            # continue with next run


if __name__ == '__main__':
    main()
