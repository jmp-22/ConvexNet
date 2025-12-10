"""Plot how IoU and our_chamfer change as a function of number of convexes.

Usage examples:
  # plot dog convex sweep, default filters (include all planes/iterations/temperature)
  python ablation_models/plot_convex_sweep.py --object dog

  # fix planes=25 and iterations=2000
  python ablation_models/plot_convex_sweep.py --object dog --num_convexes 16 --num_iterations 2000

The script saves a PNG under `ablation_models/convex_sweep_{object}.png` and also prints the aggregated dataframe.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_CSV = "ablation_models/abalation_with_surface_extra.csv"
OUT_DIR = "ablation_models/graphs"


def aggregate_by_convexes(df: pd.DataFrame, group_cols=None):
    """Group by num_planes and compute mean/std for iou and our_chamfer.

    This file performs a plane sweep (K fixed). Default grouping is by 'num_planes'.
    """
    if group_cols is None:
        group_cols = ['num_planes']

    agg = df.groupby(group_cols).agg(
        iou_mean=('iou', 'mean'),
        iou_std=('iou', 'std'),
        chamfer_mean=('our_chamfer', 'mean'),
        chamfer_std=('our_chamfer', 'std'),
        count=('iou', 'count')
    ).reset_index()
    return agg


def plot_metrics(agg_df: pd.DataFrame, object_name: str, out_path: str):
    # match the temperature script layout
    sns.set(style='whitegrid')
    fig, ax1 = plt.subplots(figsize=(8, 5))

    # ensure sorted by num_planes
    agg_df = agg_df.sort_values('num_planes')
    x = agg_df['num_planes']

    # IoU on left axis (blue, circle)
    ax1.plot(x, agg_df['iou_mean'], marker='o', color='tab:blue', label='IoU')
    ax1.fill_between(x, agg_df['iou_mean'] - agg_df['iou_std'], agg_df['iou_mean'] + agg_df['iou_std'], color='tab:blue', alpha=0.2)
    ax1.set_xlabel('Number of Planes')
    ax1.set_ylabel('IoU (higher is better)', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    # Chamfer on right axis (orange, square)
    ax2 = ax1.twinx()
    ax2.plot(x, agg_df['chamfer_mean'], marker='s', color='tab:orange', label='our_chamfer')
    ax2.fill_between(x, agg_df['chamfer_mean'] - agg_df['chamfer_std'], agg_df['chamfer_mean'] + agg_df['chamfer_std'], color='tab:orange', alpha=0.2)
    ax2.set_ylabel('Chamfer Distance (lower is better)', color='tab:orange')
    ax2.tick_params(axis='y', labelcolor='tab:orange')

    plt.title(f'Plane sweep (K=16, I=4000, T=1.0) - {object_name}')

    # set x ticks to the desired plane values
    desired_ticks = [6, 15, 25, 50]
    ticks = [t for t in desired_ticks if t in list(x)]
    if ticks:
        ax1.set_xticks(ticks)

    # combine legends
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='best')

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main(args):
    original_df = pd.read_csv(DATA_CSV)

    # filter by object
    for object_name in original_df['object'].unique():
        
        df = original_df[original_df['object'] == object_name]
        # enforce convexes fixed at 16 unless explicitly provided
        if args.num_convexes is not None:
            df = df[df['num_convexes'] == args.num_convexes]
        else:
            df = df[df['num_convexes'] == 16]
        if args.num_iterations is not None:
            df = df[df['num_iterations'] == args.num_iterations]
        if args.temperature is not None:
            df = df[df['temperature'] == args.temperature]

        # restrict to the desired plane values for the sweep
        desired_planes = [6, 15, 25, 50]
        df = df[df['num_planes'].isin(desired_planes)]

        if df.empty:
            # skip if no matching rows for this object
            print(f"Skipping {object_name}: no rows after filtering for K=16 and planes={desired_planes}")
            continue

        agg = aggregate_by_convexes(df)
        print(agg)

        os.makedirs(OUT_DIR, exist_ok=True)
        out_png = Path(OUT_DIR) / f"plane_sweep_K16_{object_name}.png"
        plot_metrics(agg, object_name, str(out_png))
        print(f"Saved plot to {out_png}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot convex sweep for IoU and Chamfer')
    parser.add_argument('--num-convexes', type=int, help='filter by number of convexes (optional)', default=16)
    parser.add_argument('--num-iterations', type=int, help='filter by number of iterations (optional)', default=4000)
    parser.add_argument('--temperature', type=float, help='filter by temperature (optional)', default=1.0)
    args = parser.parse_args()

    main(args)