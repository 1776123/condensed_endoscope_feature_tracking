"""Simple SIFT detection and matching on two ESS-IO endoscopic frames."""
from pathlib import Path
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from src.dataset import get_image_paths, load_image, get_timestamp
from src.field_of_view_mask import create_fov_mask
from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():
    sequence = 'Left1End'
    frame_index = 34270
    frame_gap = 10
    max_features = 150
    ratio_threshold = 0.60

    paths = get_image_paths(sequence)
    image1 = load_image(paths[frame_index])
    image2 = load_image(paths[frame_index + frame_gap])
    mask = create_fov_mask(image1.shape, FOV_CENTER, FOV_RADIUS, FOV_MARGIN)
    mask = mask.astype(np.uint8) * 255
    gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY)

    # Detect scale-space extrema and compute 128-dimensional descriptors.
    sift = cv2.SIFT_create(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.02, edgeThreshold=15, sigma=1.6)
    start = time.perf_counter()
    kp1, desc1 = sift.detectAndCompute(gray1, mask)
    kp2, desc2 = sift.detectAndCompute(gray2, mask)
    print("Frame 1 keypoints:", len(kp1))
    print("Frame 2 keypoints:", len(kp2))
    print("Valid mask pixels:", np.count_nonzero(mask))
    detection_time = time.perf_counter() - start
    if desc1 is None or desc2 is None or len(desc2) < 2:
        print('Insufficient SIFT descriptors for matching.')
        return

    # Two nearest neighbors and Lowe's ratio test.
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    start = time.perf_counter()
    neighbors = matcher.knnMatch(desc1, desc2, k=2)
    matches = [pair[0] for pair in neighbors if len(pair) == 2
               and pair[0].distance < ratio_threshold * pair[1].distance]
    # Keep at most one source match per destination feature.
    unique = {}
    for m in sorted(matches, key=lambda m: m.distance):
        unique.setdefault(m.trainIdx, m)
    matches = list(unique.values())
    matching_time = time.perf_counter() - start
    p1 = np.array([k.pt for k in kp1], dtype=float).reshape(-1, 2)
    p2 = np.array([k.pt for k in kp2], dtype=float).reshape(-1, 2)
    a = np.array([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    b = np.array([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 2)
    flow = b - a
    displacement = np.linalg.norm(flow, axis=1)
    print(f'Frames: {frame_index+1} -> {frame_index+frame_gap+1}')
    print(f'Elapsed time: {(get_timestamp(paths[frame_index+frame_gap])-get_timestamp(paths[frame_index]))/1e9:.6f} s')
    print(f'SIFT features: {len(kp1)} / {len(kp2)}')
    print(f'Accepted matches: {len(matches)}')
    print(f'Match yield: {100*len(matches)/len(kp1):.2f}%')
    print(f'Detection and description: {1000*detection_time:.2f} ms')
    print(f'Matching and filtering: {1000*matching_time:.2f} ms')
    if len(matches):
        print(f'Mean displacement: {displacement.mean():.2f} px')
        print(f'Max displacement: {displacement.max():.2f} px')

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), layout='constrained')
    axes[0,0].imshow(image1)
    axes[0,0].scatter(p1[:,0], p1[:,1], c='lime', s=8)
    axes[0,0].set_title(f'Initial SIFT features ({len(kp1)})')
    axes[0,1].imshow(image2)
    axes[0,1].scatter(b[:,0], b[:,1], c='cyan', s=8)
    axes[0,1].set_title(f'Accepted SIFT correspondences ({len(matches)})')
    axes[1,0].imshow(image1)
    axes[1,0].quiver(a[:,0], a[:,1], flow[:,0], flow[:,1], color='yellow',
                     angles='xy', scale_units='xy', scale=1.0, width=0.002)
    axes[1,0].set_title('Sparse motion field (actual scale)')
    axes[1,1].imshow(image2)
    if matches:
        distances = np.array([m.distance for m in matches])
        sc = axes[1,1].scatter(b[:,0], b[:,1], c=distances, cmap='RdYlGn_r', s=15)
        fig.colorbar(sc, ax=axes[1,1], label='SIFT descriptor L2 distance')
    axes[1,1].set_title('Descriptor matching distance')
    for ax in axes.flat:
        ax.axis('off')
    fig.suptitle(f'{sequence} | Frames {frame_index+1} to {frame_index+frame_gap+1}')
    output = Path(__file__).resolve().parents[1] / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    name = f'sift_{sequence}_{frame_index+1}_gap{frame_gap}'
    fig.savefig(output / f'{name}.png', dpi=300, bbox_inches='tight')
    # Side-by-side match lines for an optional presentation figure.
    canvas = cv2.drawMatches(image1, kp1, image2, kp2, matches, None,
                             flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
                             matchColor=(0,255,255))
    plt.imsave(output / f'{name}_matches.png', canvas)
    print(f'Figures saved to: {output}')
    plt.show()


if __name__ == '__main__':
    main()
