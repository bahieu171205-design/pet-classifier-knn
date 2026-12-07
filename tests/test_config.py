import pytest

from config import (
    DEFAULT_FEATURE_GROUPS,
    DEFAULT_K,
    DEFAULT_METRIC,
    DEFAULT_VOTE,
    K_CHOICES,
    METRIC_LABELS,
    VOTE_LABELS,
    active_feature_groups,
    display_name,
    snap_k,
)


def test_cv_defaults_match_seed_42_summary():
    assert DEFAULT_K in K_CHOICES
    assert DEFAULT_K == 15
    assert DEFAULT_METRIC == "manhattan"
    assert DEFAULT_VOTE == "distance"
    assert "texture" in DEFAULT_FEATURE_GROUPS
    assert display_name(METRIC_LABELS, DEFAULT_METRIC) == "Manhattan"
    assert display_name(VOTE_LABELS, DEFAULT_VOTE) == "Theo khoảng cách"


def test_snap_k_to_survey_grid():
    assert snap_k(19) == 19
    assert snap_k(5) == 5
    assert snap_k(1) == 1
    assert snap_k(25) == 25
    assert snap_k(18) == 19
    assert snap_k(16) == 15
    assert snap_k(2) == 1
    assert snap_k(20) == 19


def test_active_feature_groups_can_drop_texture():
    assert active_feature_groups() == ["color", "geometry", "texture"]
    assert active_feature_groups(True) == ["color", "geometry", "texture"]
    assert active_feature_groups(False) == ["color", "geometry"]


def test_display_name_unknown_raises():
    with pytest.raises(KeyError):
        display_name(METRIC_LABELS, "hamming")
