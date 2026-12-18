import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts/analysis"))

from score_d040 import holm, sign_flip_p  # noqa: E402


def test_sign_flip_extremes():
    assert sign_flip_p([0.1] * 8) == 2 / 256
    assert sign_flip_p([0.1, -0.1]) == 1.0


def test_holm_is_monotone():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
