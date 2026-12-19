"""Sequential pyramidal Lucas-Kanade tracking on ESS-IO endoscopic video."""
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from src.dataset import get_image_paths, load_image
from src.field_of_view_mask import create_fov_mask
from src.features import (compute_gradients, compute_structure_tensor,
                          shi_tomasi_response, select_features)
from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def track_lk(gray1, gray2, points, params, fb_threshold):
    """Return new coordinates, FB errors, forward validity, final validity."""
    points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 2)
    new = np.full_like(points, np.nan)
    errors = np.full(len(points), np.inf)
    forward = np.zeros(len(points), dtype=bool)
    valid = forward.copy()
    if not len(points):
        return new, errors, forward, valid
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        gray1, gray2, points.reshape(-1, 1, 2), None, **params)
    if tracked is None or status is None:
        return new, errors, forward, valid
    new = tracked.reshape(-1, 2)
    forward = status.ravel().astype(bool) & np.isfinite(new).all(axis=1)
    ids = np.flatnonzero(forward)
    if len(ids):
        back, status_back, _ = cv2.calcOpticalFlowPyrLK(
            gray2, gray1, np.ascontiguousarray(new[ids]).reshape(-1, 1, 2),
            None, **params)
        if back is not None and status_back is not None:
            errors[ids] = np.linalg.norm(back.reshape(-1, 2) - points[ids], axis=1)
            valid[ids] = (status_back.ravel().astype(bool)
                          & np.isfinite(errors[ids]) & (errors[ids] < fb_threshold))
    cx, cy = FOV_CENTER
    radius = FOV_RADIUS - FOV_MARGIN
    h, w = gray2.shape
    valid &= ((new[:, 0] - cx)**2 + (new[:, 1] - cy)**2 <= radius**2)
    valid &= ((new[:, 0] >= 0) & (new[:, 0] < w)
              & (new[:, 1] >= 0) & (new[:, 1] < h))
    return new, errors, forward, valid


def main():
    sequence = 'Left1End'
    start_frame = 34270  # zero-based index; displayed frame 34271
    num_frames = 40
    frame_gap = 1
    sigma = 2.0
    threshold = 0.05
    window_size = 21
    max_features = 150
    fb_threshold = 1.5
    trail_length = 40
    playback_fps = 5
    show_preview = True
    lk_params = dict(winSize=(31, 31), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                               30, 0.01))

    paths = get_image_paths(sequence)
    indices = list(range(start_frame, min(start_frame + num_frames * frame_gap,
                                           len(paths)), frame_gap))
    if not indices:
        raise ValueError('Starting frame is outside the sequence.')
    image = load_image(paths[indices[0]])
    h, w = image.shape[:2]
    mask = create_fov_mask(image.shape, FOV_CENTER, FOV_RADIUS, FOV_MARGIN)
    ix, iy = compute_gradients(image)
    mxx, myy, mxy = compute_structure_tensor(ix, iy, sigma=sigma)
    points, _ = select_features(shi_tomasi_response(mxx, myy, mxy), mask,
                                threshold=threshold, window_size=window_size,
                                max_features=max_features)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    initial_count = len(points)
    if not initial_count:
        print('No initial features detected.')
        return
    initial_points = points.copy()
    feature_ids = np.arange(initial_count)
    trails = [[p.copy()] for p in points]
    colors = np.random.default_rng(42).integers(80, 256, size=(initial_count, 3))
    previous_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    output_dir = Path(__file__).resolve().parents[1] / 'figures'
    output_dir.mkdir(parents=True, exist_ok=True)
    video_path = output_dir / 'lk_tracking_40.mp4'
    csv_path = output_dir / 'lk_tracking_statistics_40.csv'
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'),
                             playback_fps, (w, h))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError('Could not open MP4 video writer.')
    statistics = []
    window = 'Pyramidal Lucas-Kanade Tracking'
    try:
        if show_preview:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 1200, 750)
        for step, frame_index in enumerate(indices):
            start = time.perf_counter()
            mean_fb = mean_step = np.nan
            forward_count = 0
            tracking_runtime = 0.0
            if step:
                image = load_image(paths[frame_index])
                current_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                if len(points):
                    t0 = time.perf_counter()
                    new, errors, forward, valid = track_lk(
                        previous_gray, current_gray, points, lk_params, fb_threshold)
                    tracking_runtime = time.perf_counter() - t0
                    forward_count = int(forward.sum())
                    if valid.any():
                        mean_fb = float(errors[valid].mean())
                        mean_step = float(np.linalg.norm(new[valid] - points[valid], axis=1).mean())
                    points = new[valid]
                    feature_ids = feature_ids[valid]
                    trails = [trail for trail, keep in zip(trails, valid) if keep]
                    for trail, point in zip(trails, points):
                        trail.append(point.copy())
                        if len(trail) > trail_length:
                            trail.pop(0)
                previous_gray = current_gray
            display = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            for feature_id, trail in zip(feature_ids, trails):
                color = tuple(int(c) for c in colors[feature_id])
                xy = np.round(trail).astype(np.int32).reshape(-1, 1, 2)
                if len(xy) > 1:
                    cv2.polylines(display, [xy], False, color, 2, cv2.LINE_AA)
                x, y = np.round(trail[-1]).astype(int)
                cv2.circle(display, (x, y), 5, color, -1, cv2.LINE_AA)
                cv2.putText(display, str(feature_id), (x+7, y-7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            survival = 100 * len(points) / initial_count
            cumulative = (float(np.linalg.norm(points-initial_points[feature_ids], axis=1).mean())
                          if len(points) else np.nan)
            lines = [f'Pyramidal LK | Frame {step+1}/{len(indices)}',
                     f'Features: {len(points)}/{initial_count}',
                     f'Retention: {survival:.1f}%',
                     f'Mean FB error: {mean_fb:.2f} px',
                     f'Cumulative motion: {cumulative:.2f} px']
            for i, line in enumerate(lines):
                cv2.putText(display, line, (30, 150+i*40), cv2.FONT_HERSHEY_SIMPLEX,
                            0.85, (0,255,0), 2, cv2.LINE_AA)
            runtime = time.perf_counter() - start
            statistics.append([frame_index+1, step+1, len(points), survival,
                               forward_count, mean_fb, mean_step, cumulative,
                               tracking_runtime, runtime])
            writer.write(display)
            print(f'Frame {step+1}/{len(indices)} | Tracks: {len(points)}/{initial_count}'
                  f' | Retention: {survival:.1f}% | FB: {mean_fb:.3f} px')
            if show_preview:
                cv2.imshow(window, display)
                key = cv2.waitKey(max(1, round(1000/playback_fps))) & 0xFF
                if key == ord('q'):
                    break
                if key == ord(' '):
                    while True:
                        key = cv2.waitKey(50) & 0xFF
                        if key == ord('q'):
                            return
                        if key == ord(' '):
                            break
    finally:
        writer.release()
        if show_preview:
            cv2.destroyAllWindows()
        with csv_path.open('w', newline='') as f:
            out = csv.writer(f)
            out.writerow(['dataset_frame','relative_frame','retained_features',
                          'retention_percent','forward_matches','mean_fb_error',
                          'mean_step_displacement','mean_cumulative_displacement',
                          'tracking_runtime_seconds','runtime_seconds'])
            out.writerows(statistics)
        print(f'Video saved to: {video_path}')
        print(f'Statistics saved to: {csv_path}')
        if statistics:
            print(f'Final retention: {statistics[-1][3]:.1f}%')


if __name__ == '__main__':
    main()
