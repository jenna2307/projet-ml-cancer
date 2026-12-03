import pytest

from src.training.validation import should_promote


@pytest.mark.parametrize(
    ("metric", "expected"),
    [(0.75, True), (0.60, True), (0.59, False)],
    ids=["au-dessus", "a-la-limite", "en-dessous"],
)
def test_maximize_threshold(metric, expected):
    assert should_promote(metric, 0.60, "maximize") is expected


@pytest.mark.parametrize(("metric", "expected"), [(1.0, True), (2.0, True), (2.5, False)])
def test_minimize_threshold(metric, expected):
    assert should_promote(metric, 2.0, "minimize") is expected


def test_unknown_direction():
    with pytest.raises(ValueError):
        should_promote(0.5, 0.5, "bigger")
