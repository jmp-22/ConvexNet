import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_CSV = "ablation_models/abalation_with_surface_extra.csv"
OUT_DIR = "ablation_models/graphs"


def aggregate_by_temp_and_object(df: pd.DataFrame):
    # produces dataframe with columns: object, temperature, iou_mean, iou_std, chamfer_mean, chamfer_std
    agg = df.groupby(['object', 'temperature']).agg(
        iou_mean=('iou', 'mean'),
        iou_std=('iou', 'std'),
        chamfer_mean=('our_chamfer', 'mean'),
        chamfer_std=('our_chamfer', 'std'),
        count=('iou', 'count')
    ).reset_index()
    return agg


def plot_all_objects(agg: pd.DataFrame, out_png: str):
    sns.set(style='whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))

    objects = agg['object'].unique()
    colors = plt.cm.tab10.colors

    for i, obj in enumerate(objects):
        sub = agg[agg['object'] == obj].sort_values('temperature')
        x = sub['temperature']
        # highlight 'rod', grey-out others
        if obj == 'rod':
            color = colors[i % len(colors)]
            lw = 2.0
            alpha_line = 1.0
            fill_alpha = 0.12
            z = 3
        else:
            color = colors[i % len(colors)]
            lw = 1.0
            alpha_line = 0.25
            fill_alpha = 0.1
            z = 2

        ax.plot(x, sub['chamfer_mean'], marker='s', linestyle='-', color=color, label=f'{obj}', linewidth=lw, alpha=alpha_line, zorder=z)
        ax.fill_between(x, sub['chamfer_mean'] - sub['chamfer_std'], sub['chamfer_mean'] + sub['chamfer_std'], color=color, alpha=fill_alpha, zorder=z-1)

    ax.set_xlabel('temperature')
    ax.set_ylabel('Cahmfer Distance (lower is better)')
    ax.set_yscale('log')
    ax.legend(loc='best', ncol=2)

    plt.title('Temperature sweep (K=16, H=15) - chamfer (all objects)')
    plt.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.savefig(out_png, dpi=300)
    plt.close()


def main():
    df = pd.read_csv(DATA_CSV)
    df = df[(df['num_convexes'] == 16) & (df['num_planes'] == 15)]
    if df.empty:
        print('No rows found for K=16 and H=15')
        return

    agg = aggregate_by_temp_and_object(df)
    out_png = Path(OUT_DIR) / 'temperature_sweep_K16_H15_all_objects_chamfer.png'
    plot_all_objects(agg, str(out_png))
    print('Saved', out_png)


if __name__ == '__main__':
    main()
