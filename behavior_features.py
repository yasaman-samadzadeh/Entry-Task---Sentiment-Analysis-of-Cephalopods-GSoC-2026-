"""
Simple, interpretable video features for exploratory cephalopod behavior analysis.

Two features (task spec):
1) Frame-to-frame motion magnitude via grayscale abs-diff (mean intensity change).
2) Extent of movement: fraction of pixels whose abs-diff exceeds a fixed threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import cv2
import numpy as np


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int
    duration_sec: float


@dataclass
class FeatureSeries:
    time_sec: np.ndarray
    motion_magnitude: np.ndarray
    motion_area_fraction: np.ndarray
    diff_threshold: int


def load_video_info(path: Union[str, Path]) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        fps = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    duration = n / fps if n > 0 else 0.0
    return VideoInfo(fps=fps, width=w, height=h, frame_count=n, duration_sec=duration)


def compute_motion_features(
    path: Union[str, Path],
    diff_threshold: int = 18,
) -> tuple[VideoInfo, FeatureSeries]:
    """
    diff_threshold: grayscale step required to count a pixel as "moving".
    """
    info = load_video_info(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    motion_mag: list[float] = []
    motion_area: list[float] = []

    ok, prev = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Video has no frames.")
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, prev_gray)
        motion_mag.append(float(diff.mean()) / 255.0)
        motion_area.append(float(np.mean(diff > diff_threshold)))
        prev_gray = gray

    cap.release()

    n = len(motion_mag)
    times = (np.arange(n, dtype=np.float64) + 1.0) / info.fps

    series = FeatureSeries(
        time_sec=times,
        motion_magnitude=np.asarray(motion_mag, dtype=np.float64),
        motion_area_fraction=np.asarray(motion_area, dtype=np.float64),
        diff_threshold=diff_threshold,
    )
    return info, series


def activity_mask(
    signal: np.ndarray,
    window: int,
    high_quantile: float = 0.65,
) -> np.ndarray:
    """Smooth signal and mark frames above a rolling high-quantile as 'high activity'."""
    if window < 3:
        window = 3
    pad = window // 2
    padded = np.pad(signal, (pad, pad), mode="edge")
    rolled = np.lib.stride_tricks.sliding_window_view(padded, window)
    smooth = rolled.mean(axis=1)
    thresh = np.quantile(smooth, high_quantile)
    return smooth > thresh


def read_frames_bgr(path: Union[str, Path], frame_indices: list[int]) -> list[np.ndarray]:
    """Decode specific 0-based frame indices; order of returned frames matches ``frame_indices``."""
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    unique = sorted(set(frame_indices))
    cache: dict[int, np.ndarray] = {}
    for idx in unique:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"Could not read frame {idx}")
        cache[idx] = frame
    cap.release()
    return [cache[i] for i in frame_indices]
