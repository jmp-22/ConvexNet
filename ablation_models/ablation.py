# CMPT464 Term Project Ablation Study
# Author: Oliver Dunkel
# Date: December 9, 2025

import numpy as np
import pandas as pd

ablationdata = pd.read_csv("ablation_models/abalation_with_surface_extra.csv")

def _rank_and_select_top(df: pd.DataFrame, k: int = 3):
	# replicate the file's original ranking logic per-object and return top-k rows
	df = df.copy()
	df['iou_rank'] = df['iou'].rank(ascending=False)
	df['final_total_loss_rank'] = df['final_total_loss'].rank(ascending=True)
	df['final_reconstruction_loss_rank'] = df['final_reconstruction_loss'].rank(ascending=True)
	df['final_uniqueness_loss_rank'] = df['final_uniqueness_loss'].rank(ascending=True)
	df['final_compactness_loss_rank'] = df['final_compactness_loss'].rank(ascending=True)
	df['chamfer_distance_rank'] = df['chamfer_improvement'].rank(ascending=False)

	df['averagerank'] = (
		df['final_total_loss_rank'] + df['final_reconstruction_loss_rank'] + df['final_uniqueness_loss_rank'] +
		df['final_compactness_loss_rank'] + (df['chamfer_distance_rank'] * 2) + (df['iou_rank'] * 2)
	) / 8

	df = df.sort_values(by='averagerank')
	return df.head(k)


top_rows = []
for obj in sorted(ablationdata['object'].unique()):
	sub = ablationdata[ablationdata['object'] == obj]
	top = _rank_and_select_top(sub, k=5)
	top_rows.append(top)

if top_rows:
	out = pd.concat(top_rows, ignore_index=True)
else:
	out = pd.DataFrame()

out.to_csv('ablation_models/ablation_top_models.csv', index=False)