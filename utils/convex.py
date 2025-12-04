"""Module defining the Convex Primitives model and associated loss functions."""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Define the Convex Model Network
class ConvexPrimitives(nn.Module):
    """Learnable convex decomposition using half-space constraints"""

    def __init__(self, K=16, H=15):
        """
        Args:
            K: Number of convex primitives
            H: Number of planes per convex
        """
        super().__init__()
        self.K = K
        self.H = H

        # Learnable parameters

        # Translations for each convex primitive
        self.translations = nn.Parameter(torch.randn(K, 3) * 0.5)  # [K, 3]

        # Smoothness parameters for softmax approximation, initialized to 0.01
        self.smoothness = nn.Parameter(torch.ones(K, 1) * 0.01)  # [K, 1]

        # Plane normals and offsets for half-space constraints
        self.plane_normals = nn.Parameter(torch.randn(K, H, 3))  # [K, H, 3]

        # Plane offsets (d in n·x + d = 0)
        self.plane_offsets = nn.Parameter(torch.randn(K, H) * 0.5)  # [K, H]
        
    def forward(self, query_points):
        """
        Compute sharp occupancy at query points.
        Follows CvxNet logic but encourages binary occupancy.
        
        Args:
            query_points: [N, 3] tensor of 3D points
        Returns:
            occupancy: [N] tensor in [0, 1], closer to 0 or 1
        """
        N = query_points.shape[0]

        # Normalize plane normals
        normals = F.normalize(self.plane_normals, dim=-1)  # [K, H, 3]

        # Compute signed distance: n·x + d
        # Expand shapes for broadcasting
        pts = query_points.view(N, 1, 1, 3)        # [N, 1, 1, 3]
        norms = normals.unsqueeze(0)               # [1, K, H, 3]
        offsets = self.plane_offsets.unsqueeze(0)  # [1, K, H]

        sd = (pts * norms).sum(-1) + offsets       # [N, K, H]

        # LogSumExp as smooth max over planes in a convex
        # Clamp smoothness to small positive range to avoid outputs near 0.5
        smooth = torch.clamp(self.smoothness, 0.01, 0.03)
        lse = torch.logsumexp(sd / smooth.unsqueeze(0), dim=-1)  # [N, K]

        # No extra multiplication by smoothness (keeps sharpness)

        # Sigmoid to convert to occupancy
        # Optional temperature to push outputs toward 0/1
        # value of temperature should probabily be minimal
        # TODO: experiment with different temperatures
        temperature = 1.1
        convex_occ = torch.sigmoid(-lse * temperature)  # [N, K]

        # Union of convexes: 1 - prod(1 - C_k)
        occupancy = 1 - torch.prod(1 - convex_occ + 1e-8, dim=-1)

        return occupancy

    def old_forward(self, query_points):
        """
        Now deprecated. Compute occupancy at query points.
        Would return a very soft min/max, meaning points
        were distributed around 0.5 instead of peaks at 0 and 1.

        Args:
            query_points: [N, 3] tensor of 3D points

        Returns:
            occupancy: [N] tensor of occupancy values in [0, 1]
        """
        # N = query_points.shape[0] # number of query points
        # K = number of convexes
        # H = number of planes per convex

        # Normalize plane normals to unit length
        normals = F.normalize(self.plane_normals, dim=-1)  # [K, H, 3]

        # Compute signed distance for each point to each plane
        # query_points: [N, 3]
        # normals: [K, H, 3]
        # Result: [N, K, H]
        points_expanded = query_points.unsqueeze(1).unsqueeze(2)  # [N, 1, 1, 3]
        normals_expanded = normals.unsqueeze(0)  # [1, K, H, 3]
        offsets_expanded = self.plane_offsets.unsqueeze(0)  # [1, K, H]

        # Signed distance: n · x + d
        signed_distances = (points_expanded * normals_expanded).sum(
            dim=-1
        ) + offsets_expanded  # [N, K, H]

        # LogSumExp to approximate max (smooth version)
        # For each convex, find the "most violated" constraint
        smoothness_expanded = self.smoothness.unsqueeze(0)  # [1, K, 1]
        smoothness_for_lse = smoothness_expanded.expand(1, self.K, self.H)  # [1, K, H]

        phi = torch.logsumexp(
            signed_distances / (smoothness_for_lse + 1e-6), dim=-1
        )  # [N, K]
        phi = phi * smoothness_expanded.squeeze(-1)  # [N, K]

        # Convert to occupancy with sigmoid
        # phi < 0 means inside (all constraints satisfied)
        # output of 1 means inside, 0 means outside
        convex_occupancy = torch.sigmoid(-phi)  # [N, K]

        # Union of all convexes: 1 - ∏(1 - C_k)
        # Equivalent to: 1 - product of "outside" probabilities
        # Add small epsilon for numerical stability
        union_occupancy = 1 - torch.prod(1 - convex_occupancy + 1e-8, dim=-1)  # [N]

        return union_occupancy


# Loss functions

def weighted_reconstruction_loss(pred_occ, gt_occ):
    """
    Weighted MSE loss to handle class imbalance

    Args:
        pred_occ: [N] predicted occupancy
        gt_occ: [N] ground truth occupancy
    """
    # Count inside/outside
    n_inside = gt_occ.sum()
    n_outside = len(gt_occ) - n_inside
    n_total = len(gt_occ)

    # Compute weights (inverse frequency)
    weight_inside = n_outside / n_total
    weight_outside = n_inside / n_total

    # Apply weights
    weights = torch.where(gt_occ > 0.5, weight_inside, weight_outside)

    # Weighted MSE
    loss = weights * (pred_occ - gt_occ) ** 2
    return loss.mean()


def unweighted_reconstruction_loss(pred_occ, gt_occ):
    """
    Standard (unweighted) mean squared error reconstruction loss.

    Args:
        pred_occ: [N] predicted occupancy (tensor)
        gt_occ: [N] ground truth occupancy (tensor)
    Returns:
        Scalar tensor loss (MSE)
    """
    # Ensure same dtype/device
    pred = pred_occ
    gt = gt_occ

    loss = (pred - gt) ** 2
    return loss.mean()

def uniqueness_loss(model, eps=1e-6):
    """
    Encourage convexes to be distinct (prevent redundancy)
    Penalize overlapping or very close convex centers.
    """
    translations = model.translations  # [K, 3]
    K = translations.shape[0]

    # Pairwise distances between convex centers
    dists = torch.cdist(translations, translations)  # [K, K]

    # Exclude diagonal
    mask = 1 - torch.eye(K, device=translations.device)

    # Penalize small distances more strongly
    # Use inverse distance (or exp(-distance)) normalized by number of pairs
    penalty = (torch.exp(-dists) * mask).sum() / (K * (K - 1))

    return penalty

def old_uniqueness_loss(model):
    """
    Now replaced with updated loss.
    Encourage convexes to be distinct (prevent redundancy)
    Penalize overlapping translations
    """
    translations = model.translations  # [K, 3]

    # Pairwise distances between convex centers
    dists = torch.cdist(translations, translations)  # [K, K]

    # Penalize small distances (excluding diagonal)
    mask = 1 - torch.eye(model.K, device=translations.device)
    penalty = torch.exp(-dists) * mask

    return penalty.mean()

def compactness_loss(model):
    """
    Encourage convexes to be compact (not unnecessarily large)
    Penalize large offsets
    """
    return (model.plane_offsets**2).mean()

def translation_loss(model):
    """Soft penalty for far translations instead of hard clamp"""
    distances = torch.norm(model.translations, dim=1)
    # Penalize distances > 1.0 quadratically
    return torch.relu(distances - 1.0).pow(2).mean()

def shape_uniqueness_loss(model, points):
    """
    Unused; didn't seem to help much.
    Penalize convexes that produce similar occupancy on sampled points.
    """
    with torch.no_grad():
        # Use a small random sample of points
        idx = torch.randint(0, len(points), (2048,), device=points.device)
        sample = points[idx]

    # Forward each convex independently
    normals = F.normalize(model.plane_normals, dim=-1)
    points_expanded = sample.unsqueeze(1).unsqueeze(2)
    normals_expanded = normals.unsqueeze(0)
    offsets_expanded = model.plane_offsets.unsqueeze(0)

    signed = (points_expanded * normals_expanded).sum(-1) + offsets_expanded  # [N,K,H]
    smooth = model.smoothness.unsqueeze(0).expand(1, model.K, model.H)
    phi = torch.logsumexp(signed / (smooth + 1e-6), dim=-1)   # [N,K]
    inside = torch.sigmoid(-phi)                             # [N,K]

    # Pairwise similarity between convexes
    sim = torch.matmul(inside.T, inside) / (inside.sum(0).unsqueeze(1) + 1e-6)
    K = model.K
    mask = 1 - torch.eye(K, device=inside.device)
    return (sim * mask).mean()