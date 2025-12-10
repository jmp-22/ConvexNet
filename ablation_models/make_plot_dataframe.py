"""Create a plotting-friendly dataframe containing IoU and chamfer for 4 tests per object.

By default this script:
- loads `abalation_with_surface_extra.csv`
- for each object (dog, sofa, rod, hand, pot) selects 4 rows to plot
  (default selection: top 4 by `iou`, but selection_strategy can be changed)
- writes `ablation_models/plot_dataframe.csv` containing columns: object,run_name,num_convexes,num_planes,num_iterations,temperature,iou,our_chamfer,chamfer_improvement,selection_rank

Run: python ablation_models/make_plot_dataframe.py
"""

import argparse
import pandas as pd

DEFAULT_INPUT = "ablation_models/abalation_with_surface_extra.csv"
DEFAULT_OUTPUT = "ablation_models/plot_dataframe.csv"


def select_top_k(df, k=4, sort_by="iou", ascending=False):
    """Return top-k rows of df sorted by sort_by."""
    if sort_by not in df.columns:
        raise KeyError(f"Column '{sort_by}' not found in dataframe")
    return df.sort_values(by=sort_by, ascending=ascending).head(k)


def build_plot_dataframe(input_csv: str, output_csv: str, objects=None, k=4, strategy="iou"):
    df = pd.read_csv(input_csv)

    if objects is None:
        objects = sorted(df['object'].unique())

    rows = []
    for obj in objects:
        sub = df[df['object'] == obj].copy()
        if sub.empty:
            continue

        if strategy == "iou":
            chosen = select_top_k(sub, k=k, sort_by="iou", ascending=False)
        elif strategy == "chamfer":
            # smaller chamfer (our_chamfer) is better? In this dataset our_chamfer seems larger-is-worse,
            # but ablation.py uses chamfer_improvement (higher is better). We expose both.
            chosen = select_top_k(sub, k=k, sort_by="our_chamfer", ascending=True)
        else:
            raise ValueError("Unknown strategy: use 'iou' or 'chamfer'")

        # attach a selection rank for plotting order
        chosen = chosen.reset_index(drop=True)
        chosen['selection_rank'] = chosen.index + 1

        # keep only plotting-relevant columns
        keep_cols = [
            'object', 'run_name', 'num_convexes', 'num_planes', 'num_iterations', 'temperature',
            'iou', 'our_chamfer', 'chamfer_improvement', 'baseline_chamfer', 'selection_rank'
        ]

        for c in keep_cols:
            if c not in chosen.columns:
                chosen[c] = pd.NA

        rows.append(chosen[keep_cols])

    if rows:
        out = pd.concat(rows, ignore_index=True)
    else:
        out = pd.DataFrame(columns=['object','run_name','num_convexes','num_planes','num_iterations','temperature','iou','our_chamfer','chamfer_improvement','selection_rank'])

    out.to_csv(output_csv, index=False)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Build plotting dataframe for ablation study")
    parser.add_argument('--input', '-i', default=DEFAULT_INPUT, help='Input CSV path (relative to repo root)')
    parser.add_argument('--output', '-o', default=DEFAULT_OUTPUT, help='Output CSV path')
    parser.add_argument('--k', '-k', type=int, default=4, help='Number of runs per object to include')
    parser.add_argument('--strategy', '-s', choices=['iou','chamfer'], default='chamfer', help='Selection strategy')
    args = parser.parse_args()

    df_out = build_plot_dataframe(args.input, args.output, k=args.k, strategy=args.strategy)
    print(f"Wrote {len(df_out)} rows to {args.output}")