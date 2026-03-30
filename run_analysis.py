#!/usr/bin/env python3
"""CLI entry: print video metadata, save feature plots for the README."""

from __future__ import annotations

import argparse
from pathlib import Path

if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from behavior_features import activity_mask, compute_motion_features
from plotting import (
    build_example_frames_figure,
    build_feature_series_figure,
    rolling_mean,
)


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

    r = float(np.corrcoef(feat.motion_magnitude, feat.motion_area_fraction)[0, 1])
    print(f"Pearson r(magnitude, extent): {r:.3f}")

    fps = info.fps
    smooth_win = max(3, int(round(0.5 * fps)) | 1)
    rolled = rolling_mean(feat.motion_magnitude, smooth_win)
    active = activity_mask(feat.motion_magnitude, window=smooth_win, high_quantile=0.65)

    fig1 = build_feature_series_figure(feat, rolled, active, smooth_win)
    out1 = args.out_dir / "cephalopod_features.png"
    fig1.savefig(out1, dpi=150)
    plt.close(fig1)

    fig2, sample_times = build_example_frames_figure(args.video, feat, rolled, info)
    out2 = args.out_dir / "cephalopod_example_frames.png"
    fig2.savefig(out2, dpi=150)
    plt.close(fig2)

    print()
    print("=== Example stills (from smoothed motion) ===")
    for k, v in sample_times.items():
        print(f"  {k}: t ≈ {v:.2f} s")

    print(f"\nWrote plots:\n  {out1.resolve()}\n  {out2.resolve()}")


if __name__ == "__main__":
    main()
