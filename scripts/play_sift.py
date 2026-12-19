"""Sequential SIFT matching and trajectory video for ESS-IO."""
from pathlib import Path
import csv
import time
from datetime import datetime
import cv2
import numpy as np
from src.dataset import get_image_paths, load_image
from src.field_of_view_mask import create_fov_mask
from config import FOV_CENTER, FOV_RADIUS, FOV_MARGIN


def main():
    sequence = 'Left1End'
    start_frame = 34270
    num_frames = 40
    playback_fps = 5
    max_features = 0
    ratio_threshold = 0.60
    paths = get_image_paths(sequence)
    frames = paths[start_frame:start_frame + num_frames]
    if not frames:
        raise ValueError('No frames at requested starting index.')
    image = load_image(frames[0])
    H, W = image.shape[:2]
    mask = create_fov_mask(image.shape, FOV_CENTER, FOV_RADIUS, FOV_MARGIN)
    mask = np.where(mask != 0, 255, 0).astype(np.uint8)
    sift = cv2.SIFT_create(
        nfeatures=max_features, nOctaveLayers=3,
        contrastThreshold=0.02, edgeThreshold=10, sigma=1.6
    )
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def detect(im):
        return sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), mask)

    start = time.perf_counter()
    kp_initial, desc_initial = detect(image)
    initial_detection_ms = (time.perf_counter() - start) * 1000
    print(f'First frame: {frames[0]} | mask pixels: {np.count_nonzero(mask)} | SIFT keypoints: {len(kp_initial)}', flush=True)
    if desc_initial is None or not len(kp_initial):
        raise RuntimeError('No initial SIFT features. Check frame, mask and SIFT settings against inspect_sift.py. No video was created.')

    output = Path(__file__).resolve().parents[1] / 'figures'
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    csv_path = output / f'sift_tracking_40_{stamp}.csv'
    writer = None
    video_path = None
    for extension, codec in [('mp4', 'mp4v'), ('avi', 'MJPG')]:
        candidate = output / f'sift_tracking_40_{stamp}.{extension}'
        trial = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*codec), playback_fps, (W, H))
        if trial.isOpened():
            writer, video_path = trial, candidate
            break
        trial.release()
        if candidate.exists() and candidate.stat().st_size == 0:
            candidate.unlink()
    if writer is None:
        raise RuntimeError(f'Could not open MP4 or AVI writer in {output}. Check folder permissions, disk space and OpenCV codecs.')
    print(f'Writing video: {video_path}', flush=True)
    rows = []
    rng = np.random.default_rng(42)
    window = 'SIFT sequential tracking'
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1200, 750)
        for i, path in enumerate(frames):
            image = load_image(path) if i else image
            start = time.perf_counter()
            if i == 0:
                kp, desc = kp_initial, desc_initial
                detection_ms = initial_detection_ms
            else:
                kp, desc = detect(image)
                detection_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter()
            if i == 0:
                initial_count = len(kp)
                colors = rng.integers(80, 256, (initial_count, 3))
                active = {j:j for j in range(initial_count)}
                trails = {j:[k.pt] for j,k in enumerate(kp)}
                distances = []
            else:
                # Match against all current descriptors, but only propagate initial IDs.
                candidates = []
                if previous_desc is not None and desc is not None and len(desc) >= 2:
                    for pair in matcher.knnMatch(previous_desc, desc, k=2):
                        if len(pair) == 2 and pair[0].distance < ratio_threshold * pair[1].distance:
                            if pair[0].queryIdx in active:
                                candidates.append(pair[0])
                unique = {}
                for m in sorted(candidates, key=lambda m:m.distance):
                    unique.setdefault(m.trainIdx, m)
                next_active = {}
                distances = []
                for m in unique.values():
                    if m.queryIdx not in active:
                        continue
                    fid = active[m.queryIdx]
                    next_active[m.trainIdx] = fid
                    trails[fid].append(kp[m.trainIdx].pt)
                    distances.append(m.distance)
                active = next_active
            matching_ms = (time.perf_counter() - start) * 1000 if i else 0.0
            previous_desc = desc
            display = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            for j, fid in active.items():
                color = tuple(int(c) for c in colors[fid])
                trail = np.round(trails[fid]).astype(np.int32).reshape(-1,1,2)
                if len(trail) > 1:
                    cv2.polylines(display, [trail], False, color, 2, cv2.LINE_AA)
                x,y = np.round(kp[j].pt).astype(int)
                cv2.circle(display, (x,y), 5, color, -1)
                cv2.putText(display, str(fid), (x+7,y-7), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1, cv2.LINE_AA)
            retention = 100 * len(active) / initial_count
            mean_distance = float(np.mean(distances)) if distances else float('nan')
            lines = [f'SIFT | Frame {i+1}/{len(frames)}', f'Features: {len(active)}/{initial_count}', f'Retention: {retention:.1f}%', f'Descriptor L2: {mean_distance:.2f}', f'Detect: {detection_ms:.1f} ms', f'Match: {matching_ms:.1f} ms']
            for j,line in enumerate(lines):
                cv2.putText(display, line, (30,150+j*40), cv2.FONT_HERSHEY_SIMPLEX,.85,(0,255,0),2,cv2.LINE_AA)
            rows.append([start_frame+i+1,i+1,len(kp),len(active),retention,mean_distance,detection_ms,matching_ms])
            print(f'Frame {i+1}/{len(frames)} | Tracks: {len(active)}/{initial_count} | Retention: {retention:.1f}%')
            writer.write(display)
            cv2.imshow(window, display)
            key = cv2.waitKey(int(1000/playback_fps)) & 0xff
            if key == ord('q'):
                break
            if key == ord(' '):
                while True:
                    key = cv2.waitKey(50) & 0xff
                    if key == ord('q'):
                        return
                    if key == ord(' '):
                        break
    finally:
        writer.release()
        cv2.destroyAllWindows()
        with csv_path.open('w',newline='') as f:
            out = csv.writer(f)
            out.writerow(['dataset_frame','relative_frame','detected_keypoints','retained_features','retention_percent','mean_descriptor_distance','detection_ms','matching_ms'])
            out.writerows(rows)
        if rows:
            print(f'Video saved to: {video_path} ({len(rows)} frames)')
        else:
            print('No video frames were processed.')
        print(f'Statistics saved to: {csv_path}')


if __name__ == '__main__':
    main()
