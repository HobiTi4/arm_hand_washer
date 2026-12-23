"""Wiping force in MuJoCo when the glass is not where the plan has it (a piece of the full sweep in plane_error.py)."""
import numpy as np
import plane_error


def test_the_force_follows_the_glass_plane_error():
    path = plane_error.lane(v_top=0.48, v_bottom=0.36)
    force = {}
    for e in (-6, 0, 3):
        f, pushed = plane_error.wipe(path, e * 1e-3)
        force[e] = f[path[3]]
        print(f"{e:+d} mm: {force[e].mean():.1f} N [{force[e].min():.1f}, {force[e].max():.1f}], arm pushed back {pushed.max() * 1e3:.2f} mm")
    assert np.all(force[-6] == 0.0)                             # farther than the press depth: the blade does not touch
    assert 18.0 < force[0].min() and force[0].max() < 22.0      # as planned: even and in the wanted band
    assert 27.0 < force[3].min() and force[3].max() < 35.0      # 4000 N/m: ~4 N more per mm
