"""Inspect pyramidal Lucas-Kanade tracking on ESS-IO frame pairs."""
import time
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.dataset import get_image_paths, load_image, get_timestamp
from src.field_of_view_mask import create_fov_mask
from src.features import (compute_gradients, compute_structure_tensor,
                          shi_tomasi_response, select_features)
from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():
    sequence = 'Left1End'
    frame_index = 34270
    frame_gap = 10
    sigma = 2.0
    threshold = 0.05
    window_size = 21
    max_features = 150
    fb_threshold = 1.5
    arrow_scale = 1  # 5x magnification

    paths = get_image_paths(sequence)
    path1, path2 = paths[frame_index], paths[frame_index + frame_gap]
    image1, image2 = load_image(path1), load_image(path2)
    elapsed = (get_timestamp(path2) - get_timestamp(path1)) / 1e9
    mask = create_fov_mask(image1.shape, FOV_CENTER, FOV_RADIUS, FOV_MARGIN)

    Ix, Iy = compute_gradients(image1)
    Mxx, Myy, Mxy = compute_structure_tensor(Ix, Iy, sigma=sigma)
    response = shi_tomasi_response(Mxx, Myy, Mxy)
    points1, scores = select_features(response, mask, threshold=threshold,
                                     window_size=window_size, max_features=max_features)
    points1 = np.asarray(points1, dtype=np.float32).reshape(-1, 2)
    if not len(points1):
        print('No initial features detected.')
        return

    gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY)
    lk_parameters = dict(winSize=(31, 31), maxLevel=3,
                         criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                                   30, 0.01))
    start = time.perf_counter()
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        gray1, gray2, points1.reshape(-1, 1, 2), None, **lk_parameters)
    points2 = np.full_like(points1, np.nan)
    forward_valid = np.zeros(len(points1), dtype=bool)
    if tracked is not None and status is not None:
        points2 = tracked.reshape(-1, 2)
        forward_valid = status.ravel().astype(bool) & np.isfinite(points2).all(axis=1)
    indices = np.flatnonzero(forward_valid)
    fb_errors = np.full(len(points1), np.inf)
    valid = np.zeros(len(points1), dtype=bool)
    if len(indices):
        backward, status_back, _ = cv2.calcOpticalFlowPyrLK(
            gray2, gray1, points2[indices].reshape(-1, 1, 2), None, **lk_parameters)
        if backward is not None and status_back is not None:
            fb_errors[indices] = np.linalg.norm(backward.reshape(-1, 2) - points1[indices], axis=1)
            valid[indices] = (status_back.ravel().astype(bool)
                              & np.isfinite(fb_errors[indices])
                              & (fb_errors[indices] < fb_threshold))
    fb_count = int(valid.sum())
    cx, cy = FOV_CENTER
    radius = FOV_RADIUS - FOV_MARGIN
    valid &= ((points2[:, 0] - cx)**2 + (points2[:, 1] - cy)**2 <= radius**2)
    runtime = time.perf_counter() - start

    tracked1, tracked2 = points1[valid], points2[valid]
    errors = fb_errors[valid]
    flow = tracked2 - tracked1
    displacement = np.linalg.norm(flow, axis=1)
    print(f'Frame 1: {frame_index + 1}')
    print(f'Frame 2: {frame_index + frame_gap + 1}')
    print(f'Elapsed time: {elapsed:.6f} seconds')
    print(f'Detected features: {len(points1)}')
    print(f'Forward matches: {len(indices)}')
    print(f'Matches after FB filtering: {fb_count}')
    print(f'Matched features (after FOV): {len(tracked1)}')
    print(f'Retention: {100 * len(tracked1) / len(points1):.2f}%')
    if len(tracked1):
        print(f'Mean displacement: {displacement.mean():.6f} px')
        print(f'Max displacement: {displacement.max():.6f} px')
        print(f'Mean forward-backward error: {errors.mean():.6f} px')
    print(f'Tracking runtime: {runtime:.6f} seconds')

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    axes[0, 0].imshow(image1)
    axes[0, 0].scatter(points1[:, 0], points1[:, 1], c='lime', s=8)
    axes[0, 0].set_title(f'Initial Shi-Tomasi features ({len(points1)})')
    axes[0, 1].imshow(image2)
    axes[0, 1].scatter(tracked2[:, 0], tracked2[:, 1], c='cyan', s=8)
    axes[0, 1].set_title(f'Lucas-Kanade correspondences ({len(tracked2)})')
    axes[1, 0].imshow(image1)
    if len(flow):
        axes[1, 0].quiver(tracked1[:, 0], tracked1[:, 1], flow[:, 0], flow[:, 1],
                          color='yellow', angles='xy', scale_units='xy',
                          scale=arrow_scale, width=0.002)
    axes[1, 0].set_title(f'Sparse motion field ({1/arrow_scale:g}x magnified)')
    axes[1, 1].imshow(image2)
    scatter = axes[1, 1].scatter(tracked2[:, 0], tracked2[:, 1], c=errors,
                                 cmap='RdYlGn_r', vmin=0, vmax=fb_threshold, s=15)
    fig.colorbar(scatter, ax=axes[1, 1], label='Forward-backward error (px)')
    axes[1, 1].set_title('Correspondence consistency error')
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle(f'{sequence} | Frames {frame_index+1} to {frame_index+frame_gap+1}')
    output_dir = Path(__file__).resolve().parents[1] / 'figures'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'lk_{sequence}_{frame_index+1}_gap{frame_gap}.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'Figure saved to: {output_path}')
    plt.show()


if __name__ == '__main__':
    main()
