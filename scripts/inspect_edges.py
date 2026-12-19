"""Inspect structure tensor based edge detection in ESS-IO."""

import numpy as np
import matplotlib.pyplot as plt

from src.dataset import get_image_paths, load_image
from src.field_of_view_mask import create_fov_mask

from src.features import (
    compute_gradients,
    compute_structure_tensor,
    shi_tomasi_response,
    select_features
)

from src.edges import compute_edge_response, select_edges

from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():

    # Experiment parameters
    sequence = "Left1End"
    frame_index = 34270

    sigma = 1.5
    strength_percentile = 90
    coherence_threshold = 0.8

    # Load image
    image_paths = get_image_paths(sequence)
    image = load_image(image_paths[frame_index])

    # Generate FOV mask
    mask = create_fov_mask(
        image.shape,
        FOV_CENTER,
        FOV_RADIUS,
        FOV_MARGIN
    )

    # Compute spatial gradients
    Ix, Iy = compute_gradients(image)

    # Compute structure tensor
    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix, Iy, sigma=sigma
    )

    # Calculate edge information
    strength, coherence, orientation = compute_edge_response(
        Mxx, Myy, Mxy
    )

    # Select edge pixels
    edge_mask = select_edges(
    strength,
    coherence,
    mask,
    strength_percentile=strength_percentile,
    coherence_threshold=coherence_threshold
    )

    # Select corner features
    corner_response = shi_tomasi_response(Mxx, Myy, Mxy)
    corner_points, corner_scores = select_features(
        corner_response, mask
    )

    # Create edge overlay
    edge_overlay = image.copy()
    edge_overlay[edge_mask] = [0, 255, 255]

    # Print results
    print("Frame:", frame_index + 1)
    print("Corner features:", len(corner_points))
    print("Edge pixels:", np.count_nonzero(edge_mask))

    print(
        "Edge coverage:",
        100 * np.count_nonzero(edge_mask) / np.count_nonzero(mask),
        "%"
    )

    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original image")

    axes[0, 1].imshow(
        np.where(mask, strength, 0),
        cmap="inferno"
    )
    axes[0, 1].set_title("Edge strength")

    axes[0, 2].imshow(
        np.where(mask, coherence, 0),
        cmap="viridis",
        vmin=0,
        vmax=1
    )
    axes[0, 2].set_title("Directional coherence")

    axes[1, 0].imshow(edge_mask, cmap="gray")
    axes[1, 0].set_title("Binary edge map")

    axes[1, 1].imshow(edge_overlay)
    axes[1, 1].set_title("Edge overlay")

    axes[1, 2].imshow(edge_overlay)
    axes[1, 2].scatter(
        corner_points[:, 0],
        corner_points[:, 1],
        c="lime",
        s=8
    )
    axes[1, 2].set_title("Combined edges and corners")

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(f"{sequence} | Frame {frame_index + 1}")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()