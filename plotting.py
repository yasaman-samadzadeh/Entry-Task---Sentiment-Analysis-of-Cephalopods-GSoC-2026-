"""Matplotlib figures for cephalopod motion features (importable from notebooks)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from behavior_features import FeatureSeries, VideoInfo


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    pad = window // 2
    padded = np.pad(x, (pad, pad), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, window).mean(axis=1)


def build_feature_series_figure(
    feat: "FeatureSeries",
    rolled: np.ndarray,
    active: np.ndarray,
    smooth_win: int,
) -> plt.Figure:
    """Time series + activity shading + scatter of the two features (color = time)."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), constrained_layout=True)
    axes[1].sharex(axes[0])
    axes[2].sharex(axes[0])

    axes[0].plot(feat.time_sec, feat.motion_magnitude, color="#2c3e50", lw=0.8, label="raw")
    axes[0].plot(
        feat.time_sec, rolled, color="#e74c3c", lw=1.4, label=f"{smooth_win}-frame mean"
    )
    axes[0].set_ylabel("Mean |Δ gray| (norm.)")
    axes[0].set_title("Frame-to-frame motion magnitude")
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].plot(feat.time_sec, feat.motion_area_fraction, color="#2980b9", lw=0.9)
    axes[1].set_ylabel("Fraction of pixels")
    axes[1].set_title(
        f"Extent of movement (|Δ gray| > {feat.diff_threshold})"
    )

    axes[2].fill_between(
        feat.time_sec,
        0,
        1,
        where=active,
        color="#f39c12",
        alpha=0.35,
        step="mid",
        label="high activity (vs baseline)",
    )
    axes[2].fill_between(
        feat.time_sec,
        0,
        1,
        where=~active,
        color="#7f8c8d",
        alpha=0.2,
        step="mid",
        label="lower activity",
    )
    axes[2].plot(feat.time_sec, rolled / (rolled.max() + 1e-9), color="#2c3e50", lw=1.0)
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Activity (normalized)")
    axes[2].set_title("Behavioral readout: high vs low motion (exploratory)")
    axes[2].legend(loc="upper right", fontsize=8, frameon=True)

    sc = axes[3].scatter(
        feat.motion_area_fraction,
        feat.motion_magnitude,
        c=feat.time_sec,
        cmap="viridis",
        s=6,
        alpha=0.65,
        edgecolors="none",
    )
    axes[3].set_xlabel("Extent of movement (fraction of pixels)")
    axes[3].set_ylabel("Mean |Δ gray| (normalized)")
    axes[3].set_title("Coupling of features over time (color = time, s)")
    cb = fig.colorbar(sc, ax=axes[3], fraction=0.04, pad=0.02)
    cb.set_label("Time (s)")

    axes[2].set_xlabel("Time (s)")
    return fig


def pair_index_to_second_frame(pair_index: int) -> int:
    """Motion feature i compares frame i and i+1; show the post-transition frame."""
    return int(pair_index) + 1


def _interior_argmin_argmax(rolled: np.ndarray, info: "VideoInfo", margin_sec: float = 0.6) -> tuple[int, int]:
    """Avoid boundary transients: min/max only on an interior slice of feature indices."""
    margin = max(1, int(round(margin_sec * info.fps)))
    if len(rolled) <= 2 * margin + 2:
        return int(np.argmin(rolled)), int(np.argmax(rolled))
    sl = slice(margin, len(rolled) - margin)
    segment = rolled[sl]
    idx_lo = int(np.argmin(segment)) + margin
    idx_hi = int(np.argmax(segment)) + margin
    return idx_lo, idx_hi


def build_example_frames_figure(
    video_path: Path,
    feat: "FeatureSeries",
    rolled: np.ndarray,
    info: "VideoInfo",
) -> tuple[plt.Figure, dict[str, float]]:
    """
    Pick indices near min / median / max smoothed motion and show stills.
    Returns figure and dict of labels -> time (s) for captions.
    """
    from behavior_features import read_frames_bgr

    idx_lo, idx_hi = _interior_argmin_argmax(rolled, info)
    med = float(np.median(rolled))
    idx_mid = int(np.argmin(np.abs(rolled - med)))

    pair_indices = [idx_lo, idx_mid, idx_hi]
    frame_ids = [pair_index_to_second_frame(i) for i in pair_indices]
    max_f = info.frame_count - 1
    frame_ids = [min(max(0, f), max_f) for f in frame_ids]

    bgr_frames = read_frames_bgr(video_path, frame_ids)
    rgb = [f[..., ::-1] for f in bgr_frames]

    times: dict[str, float] = {
        "quiet": float(feat.time_sec[idx_lo]),
        "typical": float(feat.time_sec[idx_mid]),
        "busy": float(feat.time_sec[idx_hi]),
    }

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    titles = [
        f"Quieter moment (t≈{times['quiet']:.1f}s)",
        f"Typical motion (t≈{times['typical']:.1f}s)",
        f"Busier moment (t≈{times['busy']:.1f}s)",
    ]
    for ax, im, title in zip(axes, rgb, titles, strict=True):
        ax.imshow(im)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(
        "Still frames aligned to motion summary (argmin / near-median / argmax of smoothed magnitude)",
        fontsize=11,
    )
    return fig, times


def _minmax01(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-15:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def build_distribution_figure(feat: "FeatureSeries") -> plt.Figure:
    """Histograms of both feature channels (complementary to time series)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    axes[0].hist(feat.motion_magnitude, bins=48, color="#2c3e50", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("Mean |Δ gray| (normalized)")
    axes[0].set_ylabel("Count (frame pairs)")
    axes[0].set_title("Distribution of motion magnitude")

    axes[1].hist(feat.motion_area_fraction, bins=48, color="#2980b9", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[1].set_xlabel("Fraction of pixels above threshold")
    axes[1].set_ylabel("Count (frame pairs)")
    axes[1].set_title("Distribution of spatial extent of motion")
    return fig


def build_residual_figure(feat: "FeatureSeries") -> plt.Figure:
    """
    Per-frame-pair residual after independent min–max normalization of each feature.
    Values near 0: features agree in rank within this clip; large |residual|: relative emphasis differs.
    """
    m = _minmax01(feat.motion_magnitude)
    a = _minmax01(feat.motion_area_fraction)
    residual = m - a
    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    ax.axhline(0.0, color="#7f8c8d", lw=1.0, linestyle="--")
    ax.plot(feat.time_sec, residual, color="#8e44ad", lw=0.9, label="min–max(magnitude) − min–max(extent)")
    ax.fill_between(feat.time_sec, 0, residual, color="#8e44ad", alpha=0.15)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Residual (dimensionless)")
    ax.set_title("Local agreement between features (independent per-feature scaling)")
    ax.legend(loc="upper right", fontsize=8)
    return fig
