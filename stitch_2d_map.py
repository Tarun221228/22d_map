#!/usr/bin/env python3
"""
2D Map Stitcher — System 1, Step 1
===================================
Takes a top-down (or angled-down) video of a space and stitches
extracted key frames into a single panoramic 2D map.

Pipeline:
  1. Extract frames at configurable FPS
  2. Filter out blurry frames (Laplacian variance)
  3. SIFT feature detection + matching between consecutive frames
  4. RANSAC homography estimation
  5. Chain homographies to build cumulative transforms
  6. Warp all frames into a common canvas
  7. Blend overlapping regions
  8. Save the stitched result

Usage:
  python stitch_2d_map.py --video IMG_1796.MOV
  python stitch_2d_map.py --video IMG_1796.MOV --fps 3 --blur-threshold 50
"""

import argparse
import os
import sys
import time
import cv2
import numpy as np


def extract_frames(video_path, target_fps=2, max_dim=1200):
    """
    Extract frames from video at target FPS, resized for processing speed.
    
    Args:
        video_path: Path to input video
        target_fps: Frames per second to extract (lower = fewer frames, faster)
        max_dim: Max dimension to resize to (keeps aspect ratio)
    
    Returns:
        List of (frame_index, frame_image) tuples
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {os.path.basename(video_path)}")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {video_fps:.1f}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {total_frames / video_fps:.1f}s")
    print(f"  Extracting at {target_fps} FPS...")

    # Calculate frame interval
    frame_interval = int(video_fps / target_fps)
    if frame_interval < 1:
        frame_interval = 1

    frames = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            # Resize for processing speed
            h, w = frame.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
            frames.append((frame_idx, frame))

        frame_idx += 1

    cap.release()
    print(f"  Extracted {len(frames)} frames (every {frame_interval} frames)")
    return frames


def compute_blur_score(frame):
    """
    Compute blur score using Laplacian variance.
    Higher = sharper. Typical threshold: 50-100.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def filter_blurry_frames(frames, blur_threshold=50):
    """Remove frames that are too blurry for reliable feature matching."""
    print(f"\nFiltering blurry frames (threshold={blur_threshold})...")
    sharp_frames = []
    blur_scores = []

    for idx, frame in frames:
        score = compute_blur_score(frame)
        blur_scores.append(score)
        if score >= blur_threshold:
            sharp_frames.append((idx, frame))

    if blur_scores:
        print(f"  Blur scores: min={min(blur_scores):.1f}, "
              f"max={max(blur_scores):.1f}, "
              f"mean={np.mean(blur_scores):.1f}")
    print(f"  Kept {len(sharp_frames)}/{len(frames)} frames "
          f"(removed {len(frames) - len(sharp_frames)} blurry)")

    return sharp_frames


def detect_and_match(frame1, frame2, min_matches=15):
    """
    Detect SIFT features and match between two frames.
    
    Returns:
        Homography matrix (3x3) or None if matching fails
        Number of inlier matches
    """
    # Convert to grayscale
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # SIFT detector
    sift = cv2.SIFT_create(nfeatures=3000)
    kp1, desc1 = sift.detectAndCompute(gray1, None)
    kp2, desc2 = sift.detectAndCompute(gray2, None)

    if desc1 is None or desc2 is None:
        return None, 0

    if len(kp1) < min_matches or len(kp2) < min_matches:
        return None, 0

    # FLANN-based matcher (fast approximate nearest neighbor)
    index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(desc1, desc2, k=2)

    # Lowe's ratio test — keep only distinctive matches
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    if len(good_matches) < min_matches:
        return None, 0

    # Extract matched point coordinates
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # RANSAC homography
    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    # Note: H maps frame2 → frame1 coordinate system

    if H is None:
        return None, 0

    inliers = int(mask.sum())
    return H, inliers


def compute_canvas_bounds(frames, cumulative_H):
    """
    Compute the bounding box of all warped frames to determine canvas size.
    
    Returns:
        canvas_width, canvas_height, offset_x, offset_y
    """
    all_corners = []

    for i, (_, frame) in enumerate(frames):
        h, w = frame.shape[:2]
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        warped_corners = cv2.perspectiveTransform(corners, cumulative_H[i])
        all_corners.append(warped_corners)

    all_corners = np.vstack(all_corners)
    x_min, y_min = all_corners.min(axis=0).flatten()
    x_max, y_max = all_corners.max(axis=0).flatten()

    # Add padding
    padding = 50
    x_min -= padding
    y_min -= padding
    x_max += padding
    y_max += padding

    canvas_w = int(np.ceil(x_max - x_min))
    canvas_h = int(np.ceil(y_max - y_min))

    return canvas_w, canvas_h, -x_min, -y_min


def stitch_frames(frames, output_dir):
    """
    Main stitching pipeline using homography chaining.
    
    Strategy:
    - Use the MIDDLE frame as the reference (anchor) to minimize
      cumulative drift from homography chaining.
    - Chain homographies outward from center.
    """
    n = len(frames)
    if n < 2:
        print("ERROR: Need at least 2 frames to stitch")
        return None

    print(f"\n{'='*60}")
    print(f"STITCHING PIPELINE")
    print(f"{'='*60}")
    print(f"Frames to stitch: {n}")

    # ── Step 1: Compute pairwise homographies ──
    print(f"\nStep 1: Computing pairwise homographies...")
    pairwise_H = {}  # H[i] maps frame[i+1] → frame[i]

    for i in range(n - 1):
        H, inliers = detect_and_match(frames[i][1], frames[i + 1][1])
        if H is not None:
            pairwise_H[i] = H
            print(f"  Frame {i} → {i + 1}: {inliers} inliers ✓")
        else:
            print(f"  Frame {i} → {i + 1}: FAILED ✗")
            # Try to bridge gap by matching with frame i+2
            if i + 2 < n:
                H2, inliers2 = detect_and_match(frames[i][1], frames[i + 2][1])
                if H2 is not None:
                    pairwise_H[i] = H2
                    print(f"  Frame {i} → {i + 2}: {inliers2} inliers (bridged) ✓")

    if not pairwise_H:
        print("ERROR: No valid homographies found. Frames may not overlap.")
        return None

    # ── Step 2: Chain homographies relative to center frame ──
    print(f"\nStep 2: Chaining homographies (anchor = center frame)...")
    anchor = n // 2
    print(f"  Anchor frame: {anchor}")

    cumulative_H = [None] * n
    cumulative_H[anchor] = np.eye(3, dtype=np.float64)

    # Chain forward from anchor (anchor → anchor+1 → anchor+2 → ...)
    for i in range(anchor, n - 1):
        if cumulative_H[i] is not None and i in pairwise_H:
            # pairwise_H[i] maps frame[i+1] → frame[i]
            # cumulative_H[i] maps frame[i] → anchor
            # So frame[i+1] → anchor = cumulative_H[i] @ pairwise_H[i]
            cumulative_H[i + 1] = cumulative_H[i] @ pairwise_H[i]
        elif cumulative_H[i] is not None:
            print(f"  WARNING: Chain broken at frame {i + 1}")
            break

    # Chain backward from anchor (anchor → anchor-1 → anchor-2 → ...)
    for i in range(anchor, 0, -1):
        if cumulative_H[i] is not None and (i - 1) in pairwise_H:
            # pairwise_H[i-1] maps frame[i] → frame[i-1]
            # We need the inverse: frame[i-1] → frame[i]
            H_inv = np.linalg.inv(pairwise_H[i - 1])
            cumulative_H[i - 1] = cumulative_H[i] @ H_inv
        elif cumulative_H[i] is not None:
            print(f"  WARNING: Chain broken at frame {i - 1}")
            break

    # Filter to only frames with valid transforms
    valid = [(i, frames[i]) for i in range(n) if cumulative_H[i] is not None]
    valid_H = [cumulative_H[i] for i in range(n) if cumulative_H[i] is not None]

    print(f"  Valid transforms: {len(valid)}/{n}")

    if len(valid) < 2:
        print("ERROR: Too few valid transforms")
        return None

    # ── Step 3: Compute canvas bounds ──
    print(f"\nStep 3: Computing canvas bounds...")
    valid_frames = [f for _, f in valid]
    valid_frames_with_idx = [(i, f[1]) for i, f in valid]

    canvas_w, canvas_h, off_x, off_y = compute_canvas_bounds(
        valid_frames, valid_H
    )

    # Safety: limit canvas size to prevent memory issues
    max_canvas = 8000
    if canvas_w > max_canvas or canvas_h > max_canvas:
        scale = max_canvas / max(canvas_w, canvas_h)
        canvas_w = int(canvas_w * scale)
        canvas_h = int(canvas_h * scale)
        off_x *= scale
        off_y *= scale
        for k in range(len(valid_H)):
            S = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]])
            valid_H[k] = S @ valid_H[k]
        print(f"  Canvas scaled down by {scale:.2f}x to fit memory")

    print(f"  Canvas size: {canvas_w} x {canvas_h}")

    # ── Step 4: Warp and blend ──
    print(f"\nStep 4: Warping and blending frames...")

    # Translation matrix to shift everything into positive coordinates
    T = np.array([[1, 0, off_x],
                  [0, 1, off_y],
                  [0, 0, 1]], dtype=np.float64)

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.float64)
    weight_sum = np.zeros((canvas_h, canvas_w), dtype=np.float64)

    for k, (orig_idx, (frame_idx, frame)) in enumerate(valid):
        # Compute final transform: cumulative H + canvas translation
        H_final = T @ valid_H[k]

        # Warp frame onto canvas
        warped = cv2.warpPerspective(
            frame, H_final, (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        # Create weight mask (center-weighted for better blending)
        h, w = frame.shape[:2]
        # Distance from center — feather edges for smooth blending
        y_weights = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float64)
        x_weights = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float64)
        weight_mask = np.outer(y_weights, x_weights)
        weight_mask = weight_mask / (weight_mask.max() + 1e-8)
        # Clip minimum weight to avoid edge artifacts
        weight_mask = np.clip(weight_mask, 0.01, 1.0)

        warped_weight = cv2.warpPerspective(
            weight_mask, H_final, (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        # Accumulate weighted pixels
        for c in range(3):
            canvas[:, :, c] += warped[:, :, c].astype(np.float64) * warped_weight
        weight_sum += warped_weight

        print(f"  Warped frame {k + 1}/{len(valid)} (orig #{frame_idx})")

    # Normalize by weights
    valid_pixels = weight_sum > 0.01
    for c in range(3):
        canvas[:, :, c][valid_pixels] /= weight_sum[valid_pixels]

    result = np.clip(canvas, 0, 255).astype(np.uint8)

    # ── Step 5: Crop to content ──
    print(f"\nStep 5: Cropping to content area...")
    gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)

    # Find bounding box of non-black region
    coords = cv2.findNonZero(thresh)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        # Add small margin
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(result.shape[1] - x, w + 2 * margin)
        h = min(result.shape[0] - y, h + 2 * margin)
        result = result[y:y + h, x:x + w]
        print(f"  Cropped to: {w} x {h}")

    return result


def save_debug_frames(frames, output_dir):
    """Save extracted frames for debugging."""
    debug_dir = os.path.join(output_dir, "extracted_frames")
    os.makedirs(debug_dir, exist_ok=True)
    for i, (frame_idx, frame) in enumerate(frames):
        path = os.path.join(debug_dir, f"frame_{i:03d}_vid{frame_idx:05d}.jpg")
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"  Saved {len(frames)} debug frames to {debug_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Stitch top-down video frames into a 2D map"
    )
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--fps", type=float, default=2.0,
                        help="Frame extraction rate (default: 2)")
    parser.add_argument("--blur-threshold", type=float, default=30.0,
                        help="Minimum blur score to keep frame (default: 30)")
    parser.add_argument("--max-dim", type=int, default=1200,
                        help="Max frame dimension for processing (default: 1200)")
    parser.add_argument("--output-dir", default="output",
                        help="Output directory (default: output)")
    parser.add_argument("--save-debug", action="store_true",
                        help="Save extracted frames for debugging")
    args = parser.parse_args()

    # Setup
    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()

    # ── Pipeline ──
    print(f"\n{'='*60}")
    print(f"2D MAP STITCHER — Warehouse Mapping System")
    print(f"{'='*60}")

    # 1. Extract frames
    frames = extract_frames(args.video, target_fps=args.fps, max_dim=args.max_dim)

    if args.save_debug:
        save_debug_frames(frames, args.output_dir)

    # 2. Filter blurry frames
    frames = filter_blurry_frames(frames, blur_threshold=args.blur_threshold)

    if len(frames) < 2:
        print("ERROR: Not enough sharp frames. Try lowering --blur-threshold")
        sys.exit(1)

    # 3. Stitch
    result = stitch_frames(frames, args.output_dir)

    if result is None:
        print("\nERROR: Stitching failed. Possible causes:")
        print("  - Frames don't have enough overlap")
        print("  - Too much motion blur")
        print("  - Scene has too few features")
        print("  Try: --fps 4 (more frames) or --blur-threshold 20 (less strict)")
        sys.exit(1)

    # 4. Save result
    out_path = os.path.join(args.output_dir, "stitched_2d_map.png")
    cv2.imwrite(out_path, result, [cv2.IMWRITE_PNG_COMPRESSION, 5])
    print(f"\n{'='*60}")
    print(f"RESULT")
    print(f"{'='*60}")
    print(f"  Stitched map: {out_path}")
    print(f"  Size: {result.shape[1]} x {result.shape[0]}")
    print(f"  Time: {time.time() - start_time:.1f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
