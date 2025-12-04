#!/usr/bin/env python
# coding: utf-8

# `loader.ipynb`
# Load, preprocess, and visualize points.


# import necessary libraries
import numpy as np
import os
import plotly.graph_objects as go # using plotly for 3D visualization in browser
import pandas as pd
from utils.defaults import DOG, HAND, POT, ROD, SOFA, ORIGNAL_MODELS_DIR, DATA_DIR

DOG = 'dog'
HAND = 'hand'
POT = 'pot'
ROD = 'rod'
SOFA = 'sofa'

MODELS_LOCATION = ORIGNAL_MODELS_DIR
EXPORT_LOCATION = DATA_DIR


# visualize the points in 3D, color-coded by their occupancy
def plot_sdf_3d(points, occupancy, title='SDF points (x,y,z,sdf)', max_points=100000):
    # sdf_array: (N,4) columns = x,y,z,sdf
    N = points.shape[0]
    if occupancy.shape[0] != N:
        raise ValueError("Points and occupancy must have the same number of samples.")
    
    if N > max_points:
        indices = np.random.choice(N, max_points, replace=False)
        points = points[indices]
        occupancy = occupancy[indices]
        N = max_points
        
    df = pd.DataFrame({
    'x': points[:,0],
    'y': points[:,1],
    'z': points[:,2],
    'occ': occupancy
    })

    # Separate
    df1 = df[df['occ'] == 1]   # occupancy = 1 (inside surface)
    df0 = df[df['occ'] == 0]   # occupancy = 0 (outside)

    fig = go.Figure()

    # Plot points outside as less prominent
    fig.add_trace(go.Scatter3d(
    x=df0['x'], y=df0['y'], z=df0['z'],
    mode='markers',
    marker=dict(
        size=1,
        opacity=0.1,
        color='blue'
    ),
    name='occ=0'
    ))

    # Points inside are more prominent
    fig.add_trace(go.Scatter3d(
    x=df1['x'], y=df1['y'], z=df1['z'],
    mode='markers',
    marker=dict(
        size=2,
        opacity=0.9,
        color='red'
    ),
    name='occ=1'
    ))
    
    fig.update_layout(
    title=title,
    scene=dict(
        xaxis_title='X',
        yaxis_title='Y',
        zaxis_title='Z'
    )
)

    fig.show(renderer="browser")


# Get sdf points and sdf_values from 'model'.npz
# Return points and occupancy values
def open_model(model):
    filepath = os.path.join(ORIGNAL_MODELS_DIR, model, 'voxel_and_sdf.npz')
    data = np.load(filepath)
    sdf_points = data['sdf_points']
    sdf_values = data['sdf_values']
    occupancy = (sdf_values < 0).astype(float)
    return sdf_points, occupancy


data = {}
for model in [DOG, HAND, POT, ROD, SOFA]:
    points, occupancy = open_model(model)
    data[model] = {
        'points': points,
        'occupancy': occupancy
    }
    plot_sdf_3d(points, occupancy, title=f'{model.capitalize()} SDF Points')


"""
TODO: Note that the inside/outside ratio is quite imbalanced. This may impact network performance,
as the network can just guess "outside" and still very accurate (90-95%). Focus on either weighting 
inside points more heavily or conducting some tests sampling equal numbers of points from inside and outside.
"""

os.makedirs(EXPORT_LOCATION, exist_ok=True)  # create export folder if it doesn't exist

for key, value in data.items():
    shape = key
    points = value['points']
    occupancy = value['occupancy']
    print(f"Model: {key}")
    print(f"\tPoints range: [{points.min():.2f}, {points.max():.2f}]")
    print(f"\tInside ratio: {occupancy.mean():.1%}")
    print(f"\tTotal points: {len(points)}")
    
    # Export filtered point + occupancy data
    filepath = os.path.join(DATA_DIR, shape, 'points_occupancy.npz')
    np.savez_compressed(
        filepath,
        points=points[:, :3],   # N×3
        occupancy=occupancy        # N
    )

# Test loading exported data
filepath = os.path.join(DATA_DIR, DOG, 'points_occupancy.npz')
test_data = np.load(filepath)

test_points = test_data['points']
test_occupancy = test_data['occupancy']
print(f"Test loaded points shape: {test_points.shape}")
print(f"Test loaded occupancy shape: {test_occupancy.shape}")

plot_sdf_3d(test_points, test_occupancy, title='Test Loaded Dog SDF Points')