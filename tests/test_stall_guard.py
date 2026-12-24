import numpy as np
import pytest
from window_washer.stall_guard import path_tolerance

T = np.array([0.0, 1.0, 3.0])


def test_tolerance_is_a_short_piece_of_the_fastest_motion():
    q = np.zeros((3, 7))
    q[:, 0], q[:, 1] = [0.0, 0.1, 0.1], [0.0, 0.0, -0.4]         # at most 0.1 and 0.2 rad/s
    np.testing.assert_allclose(path_tolerance(T, q, 0.15), [0.02, 0.035] + [0.005] * 5)   # never 0: "use the default"


@pytest.mark.parametrize("t, max_lag", [(T, 0.0), (T, -0.1), (T, np.nan), ([0.0, 1.0, 1.0], 0.15), ([0.0, np.nan, 3.0], 0.15)])
def test_no_tolerance_is_an_error(t, max_lag):
    with np.errstate(divide="ignore", invalid="ignore"), pytest.raises(ValueError):
        path_tolerance(np.array(t), np.arange(21.0).reshape(3, 7), max_lag)
