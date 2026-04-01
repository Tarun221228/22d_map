# 2D Map Stitcher — Warehouse Mapping System

A computer vision pipeline that converts top-down video footage into a stitched 2D floor map, marking walkable paths and obstacles.

## Part of a 3-System Architecture

| System | Description | Status |
|--------|-------------|--------|
| **System 1** | Top-down 2D occupancy mapping | 🔨 In Progress |
| **System 2** | Ground-level 3D reconstruction | ⏳ Planned |
| **System 3** | Live SLAM + autonomous navigation | ⏳ Planned |

## System 1 Pipeline

```
Video → Frame Extraction → Blur Filter → SIFT Matching → Homography Chain → Warp & Blend → 2D Map
```

### Features
- Smart key frame extraction at configurable FPS
- Laplacian blur detection to skip bad frames
- SIFT feature detection + FLANN matching
- RANSAC homography estimation with Lowe's ratio test
- Center-anchored homography chaining (minimizes drift)
- Center-weighted blending for smooth seams
- Auto-cropping to content area

## Quick Start

```bash
# Setup
python3 -m venv .venv
source .venv/bin/activate
pip install opencv-python-headless numpy

# Run
python stitch_2d_map.py --video YOUR_VIDEO.MOV

# With options
python stitch_2d_map.py --video YOUR_VIDEO.MOV --fps 3 --blur-threshold 30 --save-debug
```

### Arguments

| Arg | Default | Description |
|-----|---------|-------------|
| `--video` | required | Input video path |
| `--fps` | 2.0 | Frame extraction rate |
| `--blur-threshold` | 30.0 | Min sharpness score (lower = more lenient) |
| `--max-dim` | 1200 | Max frame dimension for processing |
| `--output-dir` | output | Output directory |
| `--save-debug` | false | Save extracted frames |

## Requirements
- Python 3.10+
- OpenCV 4.x
- NumPy
