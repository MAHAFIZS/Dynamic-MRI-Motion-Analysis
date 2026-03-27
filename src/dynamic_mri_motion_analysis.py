from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def load_nifti_sequence(path: Path) -> List[np.ndarray]:
    """
    Load a NIfTI MRI file and convert it into a list of 2D frames.

    Supported cases:
    - 4D data: uses the middle axial slice across time
    - 3D data: uses slices as a pseudo-sequence

    Returns:
        List of uint8 2D frames
    """
    img = nib.load(str(path))
    data = img.get_fdata()

    print(f"Data shape: {data.shape}")

    data_min = float(np.min(data))
    data_max = float(np.max(data))
    if data_max == data_min:
        raise ValueError("MRI data appears constant; cannot normalize.")

    data = (data - data_min) / (data_max - data_min)
    data = (data * 255).astype(np.uint8)

    frames: List[np.ndarray] = []

    if data.ndim == 4:
        # Treat last axis as time, use middle slice in z
        z_mid = data.shape[2] // 2
        frames = [data[:, :, z_mid, t] for t in range(data.shape[3])]
    elif data.ndim == 3:
        # Treat slices as a pseudo-sequence
        frames = [data[:, :, z] for z in range(data.shape[2])]
    else:
        raise ValueError(f"Unsupported MRI dimensionality: {data.ndim}")

    return frames


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Light denoising and contrast stabilization for more robust optical flow.
    """
    frame_blur = cv2.GaussianBlur(frame, (5, 5), 0)
    return frame_blur


def compute_optical_flow(frame1: np.ndarray, frame2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute dense optical flow and displacement magnitude.
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev=frame1,
        next=frame2,
        flow=None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return flow, magnitude


def compute_motion_mask(magnitude: np.ndarray, threshold: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smooth magnitude map and create a binary motion mask.
    """
    magnitude_smooth = cv2.GaussianBlur(magnitude, (5, 5), 0)
    motion_mask = magnitude_smooth > threshold
    return magnitude_smooth, motion_mask


def compute_centroid(motion_mask: np.ndarray) -> Tuple[float, float]:
    """
    Compute centroid of detected motion region.
    Returns NaN, NaN if no motion region is found.
    """
    ys, xs = np.where(motion_mask)
    if len(xs) == 0:
        return float("nan"), float("nan")
    return float(np.mean(xs)), float(np.mean(ys))


def compute_metrics(magnitude: np.ndarray, motion_mask: np.ndarray) -> dict:
    """
    Quantitative motion metrics for one frame pair.
    """
    return {
        "mean_displacement": float(np.mean(magnitude)),
        "max_displacement": float(np.max(magnitude)),
        "std_displacement": float(np.std(magnitude)),
        "motion_area_ratio": float(np.mean(motion_mask)),
    }


def save_sequence_preview(frames: List[np.ndarray], output_dir: Path, max_frames: int = 8) -> None:
    """
    Save a compact preview of the loaded MRI sequence.
    """
    n = min(len(frames), max_frames)
    plt.figure(figsize=(2.5 * n, 3))
    for i in range(n):
        plt.subplot(1, n, i + 1)
        plt.imshow(frames[i], cmap="gray")
        plt.title(f"t={i}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "sequence_preview_real_mri.png", dpi=200, bbox_inches="tight")
    plt.close()


def visualize_motion(
    frame1: np.ndarray,
    frame2: np.ndarray,
    flow: np.ndarray,
    magnitude_smooth: np.ndarray,
    motion_mask: np.ndarray,
    centroid: Tuple[float, float],
    output_path: Path,
    step: int = 8,
) -> None:
    """
    Save a multi-panel visualization of motion analysis.
    """
    h, w = frame1.shape
    y, x = np.mgrid[0:h:step, 0:w:step]
    fx = flow[::step, ::step, 0]
    fy = flow[::step, ::step, 1]

    cx, cy = centroid

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 3, 1)
    plt.imshow(frame1, cmap="gray")
    plt.title("Frame t")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(frame2, cmap="gray")
    plt.title("Frame t+1")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.imshow(np.abs(frame2.astype(np.float32) - frame1.astype(np.float32)), cmap="hot")
    plt.title("Absolute Difference")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(frame1, cmap="gray")
    plt.quiver(x, y, fx, fy, color="red")
    plt.title("Optical Flow")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(magnitude_smooth, cmap="viridis")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title("Smoothed Motion Magnitude")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.imshow(frame1, cmap="gray")
    plt.imshow(motion_mask, cmap="spring", alpha=0.35)
    if not np.isnan(cx) and not np.isnan(cy):
        plt.scatter(cx, cy, marker="x", s=80)
    plt.title("Motion Mask + Centroid")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()


def save_metrics_plot(metrics_list: List[dict], output_dir: Path) -> None:
    """
    Save metric curves over time.
    """
    x = np.arange(len(metrics_list))
    mean_vals = [m["mean_displacement"] for m in metrics_list]
    max_vals = [m["max_displacement"] for m in metrics_list]
    std_vals = [m["std_displacement"] for m in metrics_list]
    area_vals = [m["motion_area_ratio"] for m in metrics_list]

    plt.figure(figsize=(10, 6))
    plt.plot(x, mean_vals, label="Mean displacement")
    plt.plot(x, max_vals, label="Max displacement")
    plt.plot(x, std_vals, label="Std displacement")
    plt.plot(x, area_vals, label="Motion area ratio")
    plt.xlabel("Frame pair index")
    plt.ylabel("Metric value")
    plt.title("Quantitative Motion Metrics Over Time")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "motion_metrics_over_time_real_mri.png", dpi=220, bbox_inches="tight")
    plt.close()


def save_centroid_plot(centroids: List[Tuple[float, float]], output_dir: Path) -> None:
    """
    Save centroid x/y trajectories across frame pairs.
    """
    xs = [c[0] for c in centroids]
    ys = [c[1] for c in centroids]
    t = np.arange(len(centroids))

    plt.figure(figsize=(10, 5))
    plt.plot(t, xs, label="Centroid X")
    plt.plot(t, ys, label="Centroid Y")
    plt.xlabel("Frame pair index")
    plt.ylabel("Centroid coordinate")
    plt.title("Motion Centroid Trajectory")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "motion_centroid_trajectory.png", dpi=220, bbox_inches="tight")
    plt.close()


def save_centroid_scatter(centroids: List[Tuple[float, float]], frame_shape: Tuple[int, int], output_dir: Path) -> None:
    """
    Save centroid positions in image coordinates.
    """
    xs = np.array([c[0] for c in centroids], dtype=float)
    ys = np.array([c[1] for c in centroids], dtype=float)

    valid = ~(np.isnan(xs) | np.isnan(ys))
    xs = xs[valid]
    ys = ys[valid]

    plt.figure(figsize=(6, 6))
    if len(xs) > 0:
        plt.scatter(xs, ys, c=np.arange(len(xs)), s=50)
    plt.xlim(0, frame_shape[1])
    plt.ylim(frame_shape[0], 0)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Centroid Positions in Image Space")
    plt.tight_layout()
    plt.savefig(output_dir / "motion_centroid_positions.png", dpi=220, bbox_inches="tight")
    plt.close()


def print_summary(metrics_list: List[dict], centroids: List[Tuple[float, float]]) -> None:
    """
    Print aggregate summary to terminal.
    """
    mean_disp = np.mean([m["mean_displacement"] for m in metrics_list]) if metrics_list else 0.0
    max_disp = np.max([m["max_displacement"] for m in metrics_list]) if metrics_list else 0.0
    mean_area = np.mean([m["motion_area_ratio"] for m in metrics_list]) if metrics_list else 0.0

    valid_centroids = [(x, y) for x, y in centroids if not (np.isnan(x) or np.isnan(y))]

    print("\n=== Real MRI Motion Analysis Summary ===")
    print(f"Frame pairs analyzed:      {len(metrics_list)}")
    print(f"Average mean displacement: {mean_disp:.4f}")
    print(f"Peak max displacement:     {max_disp:.4f}")
    print(f"Average motion area ratio: {mean_area:.4f}")
    print(f"Valid centroid estimates:  {len(valid_centroids)}")
    print("Saved outputs to the output/ directory.")


def main() -> None:
    # Change this if your filename differs
    data_path = Path("data/example4d (2).nii")
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Could not find MRI file: {data_path}")

    frames = load_nifti_sequence(data_path)

    if len(frames) < 2:
        raise ValueError("Not enough frames for motion analysis. Need at least 2 frames.")

    save_sequence_preview(frames, output_dir)

    metrics_list: List[dict] = []
    centroids: List[Tuple[float, float]] = []

    for i in range(len(frames) - 1):
        frame1 = preprocess_frame(frames[i])
        frame2 = preprocess_frame(frames[i + 1])

        flow, magnitude = compute_optical_flow(frame1, frame2)
        magnitude_smooth, motion_mask = compute_motion_mask(magnitude, threshold=0.05)
        centroid = compute_centroid(motion_mask)
        metrics = compute_metrics(magnitude_smooth, motion_mask)

        metrics_list.append(metrics)
        centroids.append(centroid)

        # Save one representative analysis figure
        if i == min(1, len(frames) - 2):
            visualize_motion(
                frame1=frame1,
                frame2=frame2,
                flow=flow,
                magnitude_smooth=magnitude_smooth,
                motion_mask=motion_mask,
                centroid=centroid,
                output_path=output_dir / "real_mri_motion_analysis.png",
            )

    save_metrics_plot(metrics_list, output_dir)
    save_centroid_plot(centroids, output_dir)
    save_centroid_scatter(centroids, frames[0].shape, output_dir)
    print_summary(metrics_list, centroids)


if __name__ == "__main__":
    main()