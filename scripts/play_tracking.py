"""Sequential structural feature tracking in endoscopic video."""

import cv2
import numpy as np
import time
import csv

from pathlib import Path

from src.dataset import get_image_paths, load_image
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


def process_frame(image, sigma):

    Ix, Iy = compute_gradients(image)

    Mxx, Myy, Mxy = compute_structure_tensor(
        Ix, Iy, sigma=sigma
    )

    tensor = normalize_structure_tensor(
        Mxx, Myy, Mxy
    )

    return tensor, Mxx, Myy, Mxy


def main():

    # Experiment parameters
    sequence = "Left1End"

    start_frame = 34270
    num_frames = 40
    frame_gap = 1

    sigma = 2.0

    threshold = 0.05
    window_size = 21
    max_features = 150

    patch_radius = 10
    search_radius = 15
    fb_threshold = 1.5

    trail_length = 40
    playback_fps = 5

    # Output directory
    output_dir = (
        Path(__file__).resolve().parents[1]
        / "figures"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = output_dir / "structural_tracking_40.mp4"
    csv_path = output_dir / "tracking_statistics_40.csv"

    image_paths = get_image_paths(sequence)

    image = load_image(image_paths[start_frame])

    H, W = image.shape[:2]

    mask = create_fov_mask(
        image.shape,
        FOV_CENTER,
        FOV_RADIUS,
        FOV_MARGIN
    )

    # Initial structural representation
    previous_tensor, Mxx, Myy, Mxy = process_frame(
        image, sigma
    )

    # Initial Shi-Tomasi detection
    response = shi_tomasi_response(
        Mxx, Myy, Mxy
    )

    points, scores = select_features(
        response,
        mask,
        threshold=threshold,
        window_size=window_size,
        max_features=max_features
    )

    initial_count = len(points)

    if initial_count == 0:
        print("No initial features detected.")
        return

    print("Initial features:", initial_count)

    initial_points = points.copy()

    feature_ids = np.arange(initial_count)

    trajectories = [
        [point.copy()] for point in points
    ]

    # Assign each feature a persistent color
    rng = np.random.default_rng(42)

    colors = rng.integers(
        80, 256,
        size=(initial_count, 3)
    )

    # Video writer
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        playback_fps,
        (W, H)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not open video writer.")

    window = "Structural Feature Tracking"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1200, 750)

    statistics = []

    end_frame = min(
        start_frame + num_frames,
        len(image_paths)
    )

    try:

        for frame_index in range(
            start_frame,
            end_frame,
            frame_gap
        ):

            start_time = time.perf_counter()

            image = load_image(image_paths[frame_index])

            mean_ssd = np.nan
            mean_fb = np.nan
            mean_step = np.nan

            if frame_index > start_frame:

                current_tensor, _, _, _ = process_frame(
                    image, sigma
                )

                if len(points) > 0:

                    # Forward structural matching
                    new_points, errors, valid = track_features(
                        previous_tensor,
                        current_tensor,
                        points,
                        patch_radius=patch_radius,
                        search_radius=search_radius,
                        mask=mask
                    )

                    # Forward-backward consistency
                    forward_indices = np.flatnonzero(valid)

                    fb_errors = np.full(
                        len(points), np.inf
                    )

                    if len(forward_indices) > 0:

                        backward, _, backward_valid = (
                            track_features(
                                current_tensor,
                                previous_tensor,
                                new_points[forward_indices],
                                patch_radius=patch_radius,
                                search_radius=search_radius,
                                mask=mask
                            )
                        )

                        fb_errors[forward_indices] = (
                            np.linalg.norm(
                                backward
                                - points[forward_indices],
                                axis=1
                            )
                        )

                        valid[forward_indices] = (
                            backward_valid
                            & np.isfinite(
                                fb_errors[forward_indices]
                            )
                            & (
                                fb_errors[forward_indices]
                                < fb_threshold
                            )
                        )

                    # Statistics for retained tracks
                    if np.any(valid):

                        mean_ssd = errors[valid].mean()

                        mean_fb = fb_errors[valid].mean()

                        mean_step = np.linalg.norm(
                            new_points[valid] - points[valid],
                            axis=1
                        ).mean()

                    # Retain consistent tracks
                    points = new_points[valid]

                    feature_ids = feature_ids[valid]

                    trajectories = [
                        trajectory
                        for trajectory, keep
                        in zip(trajectories, valid)
                        if keep
                    ]

                    # Update trajectories
                    for trajectory, point in zip(
                        trajectories, points
                    ):

                        trajectory.append(point.copy())

                        if len(trajectory) > trail_length:
                            trajectory.pop(0)

                previous_tensor = current_tensor

            # Convert RGB to OpenCV display format
            display = cv2.cvtColor(
                image,
                cv2.COLOR_RGB2BGR
            )

            # Draw trajectories
            for feature_id, trajectory in zip(
                feature_ids, trajectories
            ):

                color = tuple(
                    int(c) for c in colors[feature_id]
                )

                trail = np.round(
                    trajectory
                ).astype(np.int32).reshape(-1, 1, 2)

                if len(trail) > 1:

                    cv2.polylines(
                        display,
                        [trail],
                        False,
                        color,
                        2,
                        cv2.LINE_AA
                    )

                x, y = np.round(
                    trajectory[-1]
                ).astype(int)

                cv2.circle(
                    display,
                    (x, y),
                    5,
                    color,
                    -1
                )

                cv2.putText(
                    display,
                    str(feature_id),
                    (x + 7, y - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA
                )

            # Cumulative displacement
            mean_displacement = np.nan

            if len(points) > 0:

                mean_displacement = np.linalg.norm(
                    points - initial_points[feature_ids],
                    axis=1
                ).mean()

            survival = 100 * len(points) / initial_count

            runtime = time.perf_counter() - start_time

            relative_frame = frame_index - start_frame + 1

            information = [
                f"Frame: {relative_frame}/{num_frames}",
                f"Features: {len(points)}/{initial_count}",
                f"Retention: {survival:.1f}%",
                f"Mean SSD: {mean_ssd:.4f}",
                f"Mean FB error: {mean_fb:.2f} px",
                f"Cumulative motion: {mean_displacement:.2f} px"
            ]

            for i, line in enumerate(information):

                cv2.putText(
                    display,
                    line,
                    (30, 150 + i * 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

            statistics.append([
                frame_index + 1,
                relative_frame,
                len(points),
                survival,
                mean_ssd,
                mean_fb,
                mean_step,
                mean_displacement,
                runtime
            ])

            print(
                f"Frame {relative_frame}/{num_frames} | "
                f"Tracks: {len(points)}/{initial_count} | "
                f"Retention: {survival:.1f}%"
            )

            # Save current video frame
            writer.write(display)

            cv2.imshow(window, display)

            key = cv2.waitKey(
                int(1000 / playback_fps)
            ) & 0xFF

            if key == ord("q"):
                break

            elif key == ord(" "):

                while True:

                    key = cv2.waitKey(50) & 0xFF

                    if key == ord(" "):
                        break

                    if key == ord("q"):
                        return

    finally:

        writer.release()
        cv2.destroyAllWindows()

        # Export quantitative results
        with open(csv_path, "w", newline="") as f:

            csv_writer = csv.writer(f)

            csv_writer.writerow([
                "dataset_frame",
                "relative_frame",
                "retained_features",
                "retention_percent",
                "mean_ssd",
                "mean_fb_error",
                "mean_step_displacement",
                "mean_cumulative_displacement",
                "runtime_seconds"
            ])

            csv_writer.writerows(statistics)

        print(f"\nVideo saved to: {video_path}")
        print(f"Statistics saved to: {csv_path}")


if __name__ == "__main__":
    main()