"""Inspect structural feature tracking between endoscopic frames."""

import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path

from src.dataset import (
    get_image_paths,
    load_image,
    get_timestamp
)

from src.field_of_view_mask import create_fov_mask

from src.features import (
    compute_gradients,
    compute_structure_tensor,
    shi_tomasi_response,
    select_features
)

from src.tracking import (
    normalize_structure_tensor,
    track_features
)

from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():
    sequence = "Left1End"
    frame_index = 34270
    frame_gap = 10
    sigma = 2.0
    patch_radius = 10
    search_radius = 45
    threshold = 0.05
    window_size = 21
    max_features = 150
    fb_threshold = 1.5

    # Load frames
    image_paths = get_image_paths(sequence)

    path1 = image_paths[frame_index]
    path2 = image_paths[frame_index + frame_gap]

    image1 = load_image(path1)
    image2 = load_image(path2)

    elapsed = (
        get_timestamp(path2) - get_timestamp(path1)
    ) / 1e9

    # Create FOV mask
    mask = create_fov_mask(
        image1.shape,
        FOV_CENTER,
        FOV_RADIUS,
        FOV_MARGIN
    )

    # Frame 1 structure tensor
    Ix1, Iy1 = compute_gradients(image1)

    Mxx1, Myy1, Mxy1 = compute_structure_tensor(
        Ix1, Iy1, sigma=sigma
    )

    # Frame 2 structure tensor
    Ix2, Iy2 = compute_gradients(image2)

    Mxx2, Myy2, Mxy2 = compute_structure_tensor(
        Ix2, Iy2, sigma=sigma
    )

    # Detect features in the first frame
    response = shi_tomasi_response(
        Mxx1, Myy1, Mxy1
    )

    
    points1, scores = select_features(
    response,
    mask,
    threshold=threshold,
    window_size=window_size,
    max_features=max_features
    )

    # Normalize structure tensors
    tensor1 = normalize_structure_tensor(
        Mxx1, Myy1, Mxy1
    )

    tensor2 = normalize_structure_tensor(
        Mxx2, Myy2, Mxy2
    )

    print("Tracking features...", flush=True)

    start = time.perf_counter()

    # Estimate structural correspondences
    points2, errors, valid = track_features(
        tensor1,
        tensor2,
        points1,
        patch_radius=patch_radius,
        search_radius=search_radius,
        mask=mask
    )
    # Forward-backward consistency check
    forward_indices = np.flatnonzero(valid)

    fb_errors = np.full(len(points1), np.inf)

    if len(forward_indices) > 0:

        backward_points, backward_errors, backward_valid = (
            track_features(
                tensor2,
                tensor1,
                points2[forward_indices],
                patch_radius=patch_radius,
                search_radius=search_radius,
                mask=mask
            )
        )

        fb_errors[forward_indices] = np.linalg.norm(
            backward_points - points1[forward_indices],
            axis=1
        )

        valid[forward_indices] = (
            backward_valid
            & np.isfinite(fb_errors[forward_indices])
            & (fb_errors[forward_indices] < fb_threshold)
        )

        print("Forward matches:", len(forward_indices))
        print("Matches after FB filtering:", valid.sum())
    runtime = time.perf_counter() - start

    # Retain valid correspondences
    tracked1 = points1[valid]
    tracked2 = points2[valid]
    tracked_errors = errors[valid]

    if len(tracked1) == 0:
        print("No valid correspondences found.")
        return

    # Compute displacement vectors
    flow = tracked2 - tracked1

    displacement = np.linalg.norm(flow, axis=1)

    # Print statistics
    print("Frame 1:", frame_index + 1)
    print("Frame 2:", frame_index + frame_gap + 1)
    print("Elapsed time:", elapsed, "seconds")
    print("Detected features:", len(points1))
    print("Matched features:", len(tracked1))
    print("Mean displacement:", displacement.mean(), "px")
    print("Max displacement:", displacement.max(), "px")
    print("Mean matching error:", tracked_errors.mean())
    print("Tracking runtime:", runtime, "seconds")

    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # Initial feature positions
    axes[0, 0].imshow(image1)
    axes[0, 0].scatter(
        points1[:, 0],
        points1[:, 1],
        c="lime",
        s=8
    )
    axes[0, 0].set_title("Initial Shi-Tomasi features")

    # Estimated correspondences
    axes[0, 1].imshow(image2)
    axes[0, 1].scatter(
        tracked2[:, 0],
        tracked2[:, 1],
        c="cyan",
        s=8
    )
    axes[0, 1].set_title("Structural correspondences")

    # Sparse optical flow
    axes[1, 0].imshow(image1)

    axes[1, 0].quiver(
        tracked1[:, 0],
        tracked1[:, 1],
        flow[:, 0],
        flow[:, 1],
        color="yellow",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        width=0.002
    )

    axes[1, 0].set_title("Sparse motion field")

    # Matching error visualization
    axes[1, 1].imshow(image2)

    scatter = axes[1, 1].scatter(
    tracked2[:, 0],
    tracked2[:, 1],
    c=tracked_errors,
    cmap="RdYlGn_r",
    vmin=0.0,
    vmax=0.6,
    s=15
    )

    fig.colorbar(
        scatter,
        ax=axes[1, 1],
        label="Structural matching error"
    )

    axes[1, 1].set_title("Correspondence matching error")

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"{sequence} | "
        f"Frames {frame_index+1} to {frame_index+frame_gap+1}"
    )

    output_dir = Path(__file__).resolve().parents[1] / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / (
        f"ssd_{sequence}_{frame_index+1}"
        f"_gap{frame_gap}_radius{search_radius}.png"
    )

    plt.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    print(f"Figure saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()