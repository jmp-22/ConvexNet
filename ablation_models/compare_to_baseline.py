"""Compare top-k selected runs (plot_dataframe.csv) to baseline metrics.

Produces:
- ablation_models/compare_baseline_summary.csv
- ablation_models/compare_baseline_iou.png
- ablation_models/compare_baseline_chamfer.png

Usage:
  python ablation_models/compare_to_baseline.py
"""
import os
from pathlib import Path
import sys
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
PLOT_DF = ROOT / 'ablation_models' / 'plot_dataframe.csv'
TOP_MODELS = ROOT / 'ablation_models' / 'ablation_top_models.csv'
BASELINE_CSV = ROOT / 'convexnet_vs_spherenet.csv'
OUT_DIR = ROOT / 'ablation_models/graphs'


def load_plot_df(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Plot dataframe not found: {path}\nRun ablation_models/make_plot_dataframe.py first")
    return pd.read_csv(path)


def load_baseline(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Baseline CSV not found: {path}")
    return pd.read_csv(path)


def aggregate_plot_df(df: pd.DataFrame):
    # compute mean/std for iou and our_chamfer per object
    agg = df.groupby('object').agg(
        our_iou_mean=('iou', 'mean'),
        our_iou_std=('iou', 'std'),
        our_chamfer_mean=('our_chamfer', 'mean'),
        our_chamfer_std=('our_chamfer', 'std'),
        n=('iou', 'count'),
        baseline_chamfer_mean=('baseline_chamfer', 'mean')
    ).reset_index()
    # coerce numeric types (in case CSV had strings)
    for col in ['our_iou_mean', 'our_iou_std', 'our_chamfer_mean', 'our_chamfer_std', 'baseline_chamfer_mean']:
        if col in agg.columns:
            agg[col] = pd.to_numeric(agg[col], errors='coerce')
    return agg


def merge_with_baseline(agg_df: pd.DataFrame, baseline_df: pd.DataFrame):
    # baseline Shape column may have capitalization; normalize to lower-case object names
    baseline_df = baseline_df.copy()
    baseline_df['object'] = baseline_df['Shape'].str.lower()
    # The primary source of per-object metrics (our_iou, our_chamfer, baseline_chamfer)
    # is the aggregated plot dataframe (agg_df / ablation_top_models). Use that for most
    # values and only use baseline_df (convexnet_vs_spherenet.csv) to get the spherenet
    # baseline IoU (the 'Baseline IoU' column).

    # Start with agg_df as base and left-join the baseline IoU from baseline_df
    merged = pd.merge(agg_df, baseline_df[['object', 'Baseline IoU']], on='object', how='left')

    # Normalize: baseline_iou from the spherenet baseline CSV
    merged['baseline_iou'] = pd.to_numeric(merged.get('Baseline IoU'), errors='coerce')

    # Use the aggregated baseline_chamfer mean from agg_df if present
    if 'baseline_chamfer_mean' in merged.columns:
        merged['baseline_chamfer_effective'] = pd.to_numeric(merged['baseline_chamfer_mean'], errors='coerce')
    else:
        merged['baseline_chamfer_effective'] = pd.to_numeric(merged.get('baseline_chamfer'), errors='coerce')

    # Ensure our mean/std columns are numeric
    for col in ['our_iou_mean', 'our_iou_std', 'our_chamfer_mean', 'our_chamfer_std']:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors='coerce')

    return merged


def save_summary(merged: pd.DataFrame, out_csv: Path):
    merged.to_csv(out_csv, index=False)


def plot_comparison(merged: pd.DataFrame, out_iou: Path, out_cham: Path, dpi: int = 300, fmt: str = 'png'):
    sns.set(style='whitegrid')
    # IoU comparison
    # determine k (number of models per object) from aggregated count 'n'
    try:
        # use the most common n value (mode) or fallback to 5
        k = int(merged['n'].dropna().mode().iloc[0]) if 'n' in merged.columns and not merged['n'].dropna().empty else 5
    except Exception:
        k = 5
    fig, ax = plt.subplots(figsize=(10, 6))
    # Exclude any 'average' aggregate row from the per-object bars (it will be added as a single AVERAGE bar)
    plot_df = merged[merged['object'].str.lower() != 'average'].copy()
    # use normalized numeric columns created during merge
    x = plot_df['object'].astype(str)
    baseline_iou = pd.to_numeric(plot_df.get('baseline_iou'), errors='coerce').fillna(0)
    our_iou = pd.to_numeric(plot_df.get('our_iou_mean'), errors='coerce').fillna(0)
    our_iou_err = pd.to_numeric(plot_df.get('our_iou_std'), errors='coerce').fillna(0)

    x_idx = range(len(x))
    width = 0.35
    ax.bar([i - width/2 for i in x_idx], baseline_iou, width=width, label='Baseline IoU', color='lightgray')
    ax.bar([i + width/2 for i in x_idx], our_iou, width=width, yerr=our_iou_err, label='Ours (mean ± std)', color='tab:blue', capsize=4)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(x)
    ax.set_ylabel('IoU')
    ax.set_title(f'IoU: Baseline vs Our top-{k} mean (k={k})')

    # append average as a final grouped bar
    # baseline average: prefer explicit AVERAGE row from baseline CSV, else mean across objects
    avg_row = merged[merged['object'].str.lower() == 'average']
    if not avg_row.empty and pd.notna(avg_row.get('Baseline IoU').iloc[0]):
        baseline_avg = float(pd.to_numeric(avg_row.get('Baseline IoU').iloc[0], errors='coerce'))
    else:
        baseline_avg = float(pd.to_numeric(merged['baseline_iou'], errors='coerce').dropna().mean())

    our_avg = float(pd.to_numeric(merged['our_iou_mean'], errors='coerce').dropna().mean())

    # position for the average bar
    avg_pos = len(x_idx)
    ax.bar(avg_pos - width/2, baseline_avg, width=width, color='darkgray', label=f'Baseline avg ({baseline_avg:.3f})')
    ax.bar(avg_pos + width/2, our_avg, width=width, color='navy', label=f'Our avg ({our_avg:.3f})')

    xticks = list(x_idx) + [avg_pos]
    xticklabels = list(x) + ['AVERAGE']
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    
    # set plot resolution in dpi
    fig.set_dpi(dpi)

    ax.set_ylabel('IoU (higher is better)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_iou, dpi=dpi, format=fmt)
    plt.close()

    # Chamfer comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    # use aggregated baseline_chamfer from plot_dataframe if available, else baseline CSV
    # Use the same per-object subset (exclude 'average') used above
    baseline_ch = pd.to_numeric(plot_df.get('baseline_chamfer_effective'), errors='coerce').fillna(0)
    our_ch = pd.to_numeric(plot_df.get('our_chamfer_mean'), errors='coerce').fillna(0)
    our_ch_err = pd.to_numeric(plot_df.get('our_chamfer_std'), errors='coerce').fillna(0)

    ax.bar([i - width/2 for i in x_idx], baseline_ch, width=width, label='Baseline Chamfer', color='lightgray')
    ax.bar([i + width/2 for i in x_idx], our_ch, width=width, yerr=our_ch_err, label='Ours (mean ± std)', color='tab:orange', capsize=4)

    # append average as a final grouped bar for chamfer as well
    # baseline chamfer average: prefer explicit AVERAGE in baseline CSV, else use effective column
    eff_avg_row = merged[merged['object'].str.lower() == 'average']
    if not eff_avg_row.empty and pd.notna(eff_avg_row.get('Baseline Chamfer').iloc[0]):
        baseline_ch_avg = float(pd.to_numeric(eff_avg_row.get('Baseline Chamfer').iloc[0], errors='coerce'))
    else:
        baseline_ch_avg = float(pd.to_numeric(merged.get('baseline_chamfer_effective'), errors='coerce').dropna().mean())

    our_ch_avg = float(pd.to_numeric(merged['our_chamfer_mean'], errors='coerce').dropna().mean())

    avg_pos = len(x_idx)
    ax.bar(avg_pos - width/2, baseline_ch_avg, width=width, color='darkgray', label=f'Baseline avg ({baseline_ch_avg:.4f})')
    ax.bar(avg_pos + width/2, our_ch_avg, width=width, color='tab:orange', label=f'Our avg ({our_ch_avg:.4f})')

    # extend x ticks and labels (ensure consistent with IoU plot)
    xticks = list(x_idx) + [avg_pos]
    xticklabels = list(x) + ['AVERAGE']
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    
    # subdivide y-axis into symmetric log scale for better visibility

    ax.set_ylabel('Chamfer Distance (lower is better)')
    ax.set_yscale('linear')
    ax.set_title(f'Chamfer: Baseline vs Our top-{k} mean (k={k})')
    ax.legend()
    plt.tight_layout()
    fig.set_dpi(dpi)
    plt.savefig(out_cham, dpi=dpi, format=fmt)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Compare top-k runs to baseline metrics')
    parser.add_argument('--exclude', '-e', nargs='+', help='Objects to exclude from analysis (e.g. --exclude rod)', default=None)
    parser.add_argument('--top-k', type=int, default=5, help='Select top-k models per object before aggregating (default: 5)')
    parser.add_argument('--rank-col', type=str, default='averagerank', help='Column name to use for ranking (lower is better). Default: averagerank')
    parser.add_argument('--dpi', type=int, default=300, help='DPI for saved plots (default: 300)')
    parser.add_argument('--format', type=str, default='png', choices=['png', 'pdf', 'svg'], help='Output image format (png/pdf/svg)')
    args = parser.parse_args()

    # Prefer the explicit ablation_top_models CSV if present (produced by ablation_models/ablation.py)
    if TOP_MODELS.exists():
        plot_path = TOP_MODELS
        print(f'Using top-models file: {plot_path}')
    else:
        plot_path = PLOT_DF
        print(f'Using plot dataframe: {plot_path} (ablation_top_models.csv not found)')

    try:
        plot_df = load_plot_df(plot_path)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    # Apply exclusion list if provided (case-insensitive)
    if args.exclude:
        # args.exclude may be passed as multiple args; normalize and split comma-separated entries
        excl = []
        for item in args.exclude:
            if item is None:
                continue
            # allow comma-separated values in a single argument
            parts = [p.strip() for p in item.split(',') if p.strip()]
            excl.extend(parts)
        exclude_set = set([s.lower() for s in excl])
        if exclude_set:
            before = len(plot_df)
            plot_df = plot_df[~plot_df['object'].str.lower().isin(exclude_set)].copy()
            after = len(plot_df)
            print(f'Excluded objects: {sorted(list(exclude_set))} — rows before: {before}, after: {after}')
            if plot_df.empty:
                print('No data left after applying exclusions. Exiting.')
                sys.exit(1)

    # Select top-k rows per object according to the rank column (lower is better)
    top_k = int(args.top_k) if args.top_k and int(args.top_k) > 0 else 1
    rank_col = args.rank_col
    if rank_col not in plot_df.columns:
        print(f"Warning: rank column '{rank_col}' not found in plot dataframe. Skipping top-k selection.")
    else:
        # For each object, sort by rank_col ascending and take top_k rows
        before = len(plot_df)
        plot_df = plot_df.sort_values(by=[ 'object', rank_col ], ascending=[True, True])
        plot_df = plot_df.groupby('object', sort=False).head(top_k).reset_index(drop=True)
        after = len(plot_df)
        print(f'Selected top-{top_k} per object using rank column "{rank_col}" — rows before: {before}, after: {after}')

    try:
        baseline = load_baseline(BASELINE_CSV)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    agg = aggregate_plot_df(plot_df)
    merged = merge_with_baseline(agg, baseline)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_csv = OUT_DIR / 'compare_baseline_summary.csv'
    out_iou = OUT_DIR / f'compare_baseline_iou.{args.format}'
    out_cham = OUT_DIR / f'compare_baseline_chamfer.{args.format}'

    save_summary(merged, out_csv)
    plot_comparison(merged, out_iou, out_cham, dpi=args.dpi, fmt=args.format)

    print('Wrote summary to', out_csv)
    print('Saved IoU plot to', out_iou)
    print('Saved chamfer plot to', out_cham)


if __name__ == '__main__':
    main()
