#!/usr/bin/env python3
"""CLI entry: print video metadata, save feature plots for the README."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from behavior_features import activity_mask, compute_motion_features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/octopus_sample.ogv"),
        help="Path to input video",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("figures"),
        help="Directory for PNG outputs",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    info, feat = compute_motion_features(args.video)

    print("=== Video metadata ===")
    print(f"Path: {args.video.resolve()}")
    print(f"Frame rate (reported): {info.fps:.3f} Hz")
    print(f"Resolution: {info.width} × {info.height} px")
    print(f"Frame count (reported): {info.frame_count}")
    print(f"Duration (from count/FPS): {info.duration_sec:.2f} s")
    print()
    print("=== Feature vectors ===")
    print(f"Motion magnitude samples: {feat.motion_magnitude.shape[0]} (frame pairs)")
    print(f"Diff threshold (area feature): {feat.diff_threshold}")

    fps = info.fps
    smooth_win = max(3, int(round(0.5 * fps)) | 1)
    active = activity_mask(feat.motion_magnitude, window=smooth_win, high_quantile=0.65)

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, constrained_layout=True)

    axes[0].plot(feat.time_sec, feat.motion_magnitude, color="#2c3e50", lw=0.8, label="raw")
    rolled = np.lib.stride_tricks.sliding_window_view(
        np.pad(feat.motion_magnitude, (smooth_win // 2, smooth_win // 2), mode="edge"),
        smooth_win,
    ).mean(axis=1)
    axes[0].plot(feat.time_sec, rolled, color="#e74c3c", lw=1.4, label=f"{smooth_win}-frame mean")
    axes[0].set_ylabel("Mean |Δ gray| (normalized)")
    axes[0].set_title("Frame-to-frame motion magnitude")
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].plot(
        feat.time_sec,
        feat.motion_area_fraction,
        color="#2980b9",
        lw=0.9,
    )
    axes[1].set_ylabel("Fraction of pixels")
    axes[1].set_title(
        f"Extent of movement (pixels with |Δ gray| > {feat.diff_threshold})"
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
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Activity (normalized)")
    axes[2].set_title("Behavioral interpretation: shaded high vs low motion periods")
    axes[2].legend(loc="upper right", fontsize=8, frameon=True)

    out = args.out_dir / "cephalopod_features.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nWrote plot: {out.resolve()}")


if __name__ == "__main__":
    main()
