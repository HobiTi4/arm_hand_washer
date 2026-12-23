import numpy as np
from window_washer.stall_guard import path_tolerance


def test_tolerance_is_a_short_piece_of_the_motion():
    t = np.array([0.0, 1.0, 3.0])
    q = np.zeros((3, 7))
    q[:, 0], q[:, 1] = [0.0, 0.1, 0.1], [0.0, 0.0, -0.4]         # at most 0.1 and 0.2 rad/s
    np.testing.assert_allclose(path_tolerance(t, q), [0.04, 0.07] + [0.01] * 5)      # never 0: that means "no own limit"
