"""Structure tensor based edge detection."""

import numpy as np


def compute_edge_response(Mxx, Myy, Mxy, eps=1e-8):

    # Calculate both eigenvalues
    trace = Mxx + Myy

    discriminant = np.sqrt((Mxx - Myy)**2 + 4 * Mxy**2)

    lambda_max = (trace + discriminant) / 2
    lambda_min = (trace - discriminant) / 2

    # Ensure nonnegative eigenvalues
    lambda_max = np.maximum(lambda_max, 0)
    lambda_min = np.maximum(lambda_min, 0)

    # Eigenvalue difference
    difference = lambda_max - lambda_min

    # Calculate edge strength
    strength = np.sqrt(difference)

    # Calculate directional coherence
    coherence = difference / (lambda_max + lambda_min + eps)

    # Calculate dominant gradient orientation
    orientation = 0.5 * np.arctan2(
        2 * Mxy,
        Mxx - Myy
    )

    return strength, coherence, orientation


def select_edges(strength, coherence, mask, strength_percentile=90, coherence_threshold=0.8):

    # Calculate percentile threshold within FOV
    threshold_value = np.percentile(
        strength[mask],
        strength_percentile
    )

    # Combine selection conditions
    edge_mask = (
        mask
        & (strength > threshold_value)
        & (coherence > coherence_threshold)
    )

    return edge_mask