from pathlib import Path

import numpy as np

from behavior_features import activity_mask, compute_motion_features, load_video_info

VIDEO = Path("data/octopus_sample.ogv")


def test_video_info_is_sane():
    info = load_video_info(VIDEO)
    assert info.fps > 0
    assert info.width > 0 and info.height > 0
    assert info.frame_count > 10
    assert info.duration_sec > 1.0


def test_feature_lengths_and_ranges():
    info, feat = compute_motion_features(VIDEO, diff_threshold=18)
    n = info.frame_count - 1
    assert len(feat.time_sec) == n
    assert len(feat.motion_magnitude) == n
    assert len(feat.motion_area_fraction) == n

    assert np.all((feat.motion_magnitude >= 0.0) & (feat.motion_magnitude <= 1.0))
    assert np.all((feat.motion_area_fraction >= 0.0) & (feat.motion_area_fraction <= 1.0))


def test_activity_mask_marks_some_but_not_all_samples():
    _, feat = compute_motion_features(VIDEO, diff_threshold=18)
    mask = activity_mask(feat.motion_magnitude, window=13, high_quantile=0.65)
    frac = float(mask.mean())
    assert 0.05 < frac < 0.95
