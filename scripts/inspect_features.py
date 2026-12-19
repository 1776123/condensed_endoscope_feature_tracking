"""Inspect detected anatomical features in ESS-IO images."""

from matplotlib.colors import PowerNorm
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src.dataset import get_image_paths, load_image
from src.field_of_view_mask import create_fov_mask

from src.features import (
    compute_gradients,
    compute_structure_tensor,
    harris_response,
    shi_tomasi_response,
    select_features
)

from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():

    # Experiment parameters
    sequence = "Left1End"
    frame_index = 34270

    sequence = "Left1End"
    frame_index = 34270

    sigma = 2.0
    k = 0.04

    harris_threshold = 0.001
    shi_threshold = 0.05

    window_size = 21
    max_features = 150
  

    # Load endoscopic image
    image_paths = get_image_paths(sequence)
    image = load_image(image_paths[frame_index])

    # Generate field-of-view mask
    mask = create_fov_mask(
        image.shape,
        FOV_CENTER,
        FOV_RADIUS,
        FOV_MARGIN
    )

    # Calculate spatial derivatives
    Ix, Iy = compute_gradients(image)

    # Calculate structure tensor
    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix, Iy, sigma=sigma
    )

    # Calculate feature response maps
    harris = harris_response(Mxx, Myy, Mxy, k=k)
    shi_tomasi = shi_tomasi_response(Mxx, Myy, Mxy)

    harris_points, harris_scores = select_features(
    harris,
    mask,
    threshold=harris_threshold,
    window_size=window_size,
    max_features=max_features
    )

    shi_points, shi_scores = select_features(
        shi_tomasi,
        mask,
        threshold=shi_threshold,
        window_size=window_size,
        max_features=max_features
    )

    # Print results
    print("Sequence:", sequence)
    print("Frame:", frame_index + 1)
    print("Image shape:", image.shape)
    print("Harris features:", len(harris_points))
    print("Shi-Tomasi features:", len(shi_points))

    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Original images
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original image")

    axes[1, 0].imshow(image)
    axes[1, 0].set_title("Original image")

    # Response maps
    harris_display = np.where(mask, np.maximum(harris, 0), 0)
    shi_display = np.where(mask, np.maximum(shi_tomasi, 0), 0)

    from matplotlib.colors import PowerNorm

    axes[0, 1].imshow(
        harris_display,
        cmap="inferno",
        norm=PowerNorm(gamma=0.3)
    )
    axes[0, 1].set_title("Harris response")

    axes[1, 1].imshow(shi_display, cmap="inferno", norm=PowerNorm(gamma=0.3))
    axes[1, 1].set_title("Shi-Tomasi response")

    # Harris feature overlay
    axes[0, 2].imshow(image)
    axes[0, 2].scatter(
        harris_points[:, 0],
        harris_points[:, 1],
        c="lime",
        s=8
    )
    axes[0, 2].set_title(
        f"Harris: {len(harris_points)} features"
    )

    # Shi-Tomasi feature overlay
    axes[1, 2].imshow(image)
    axes[1, 2].scatter(
        shi_points[:, 0],
        shi_points[:, 1],
        c="cyan",
        s=8
    )
    axes[1, 2].set_title(
        f"Shi-Tomasi: {len(shi_points)} features"
    )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(f"{sequence} | Frame {frame_index + 1}")

    output_dir = Path(__file__).resolve().parents[1] / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.tight_layout()
    output_path = output_dir / "harris_shi_tomasi.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Figure saved to: {output_path}")
    plt.show()
    plt.savefig("../outputs/harris_shi_tomasi.png", dpi=300, bbox_inches="tight")

if __name__ == "__main__":
    main()