import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_CSV = "ablation_models/abalation_with_surface_extra.csv"
OUT_DIR = "ablation_models/graphs"


def aggregate_by_temperature(df: pd.DataFrame):
    agg = df.groupby(['temperature']).agg(
        iou_mean=('iou', 'mean'),
        iou_std=('iou', 'std'),
        chamfer_mean=('our_chamfer', 'mean'),
        chamfer_std=('our_chamfer', 'std'),
        count=('iou', 'count')
    ).reset_index()
    return agg


def plot_metrics(agg: pd.DataFrame, object_name: str, out_png: str):
    sns.set(style='whitegrid')
    fig, ax1 = plt.subplots(figsize=(8, 5))

    x = agg['temperature']

    # IoU on left axis
    ax1.plot(x, agg['iou_mean'], marker='o', color='tab:blue', label='IoU')
    ax1.fill_between(x, agg['iou_mean'] - agg['iou_std'], agg['iou_mean'] + agg['iou_std'], color='tab:blue', alpha=0.2)
    ax1.set_xlabel('temperature')
    ax1.set_ylabel('IoU (higher is better)', color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    # Chamfer on right axis
    ax2 = ax1.twinx()
    ax2.plot(x, agg['chamfer_mean'], marker='s', color='tab:orange', label='our_chamfer')
    ax2.fill_between(x, agg['chamfer_mean'] - agg['chamfer_std'], agg['chamfer_mean'] + agg['chamfer_std'], color='tab:orange', alpha=0.2)
    ax2.set_ylabel('Chamfer Distance (lower is better)', color='tab:orange')
    ax2.tick_params(axis='y', labelcolor='tab:orange')

    plt.title(f'Temperature sweep (K=16, H=15) - {object_name}')

    # combine legends
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='best')

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


def main():
    df = pd.read_csv(DATA_CSV)

    # restrict to K=16 and H=15
    df = df[(df['num_convexes'] == 16) & (df['num_planes'] == 15)]

    if df.empty:
        print('No rows found for K=16 and H=15 in', DATA_CSV)
        return

    os.makedirs(OUT_DIR, exist_ok=True)

    for object_name in df['object'].unique():
        sub = df[df['object'] == object_name]
        if sub.empty:
            print('Skipping', object_name)
            continue

        agg = aggregate_by_temperature(sub)
        if agg.empty:
            print('No aggregated rows for', object_name)
            continue

        out_png = Path(OUT_DIR) / f"temperature_sweep_K16_H15_{object_name}.png"
        plot_metrics(agg, object_name, str(out_png))
        print('Saved', out_png)


if __name__ == '__main__':
    main()
