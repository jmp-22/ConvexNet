This folder contains scripts to analyze ablation study results and compare them to the baseline.

compare_to_baseline.py
- Reads `ablation_top_models.csv` (preferred) or `plot_dataframe.csv` and `../convexnet_vs_spherenet.csv` baseline.
- Produces:
  - `compare_baseline_summary.csv`
  - `compare_baseline_iou.png`
  - `compare_baseline_chamfer.png`

# Find top models in `ablation_top_models.csv`