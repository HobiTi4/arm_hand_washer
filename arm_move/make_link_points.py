"""Writes link_points.npz: points on the surface of every link of the arm, for arm_guard.py. Needs only the repository:
    .venv/bin/python arm_move/make_link_points.py"""
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "sim" / "xarm7_window_head" / "scripts"), str(HERE.parent / "ros_ws" / "src" / "window_washer")]
import simlib  # noqa: E402

LINKS = ("link_base", "link1", "link2", "link3", "link4", "link5", "link6", "link7")
POINTS = 350


def surface(m, body, rng, n=6000):
    out = []
    for g in np.flatnonzero(m.geom_bodyid == body):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        k, R = m.geom_dataid[g], np.zeros(9)
        faces = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
        corners = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]][faces]
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        chosen = rng.choice(len(faces), n, p=area / area.sum())
        points = np.einsum("nk,nkj->nj", rng.dirichlet([1, 1, 1], n), corners[chosen])
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        out.append(points @ R.reshape(3, 3).T + m.geom_pos[g])
    return np.concatenate(out)


def spread(points, n):
    """n of the points, each as far from the others as possible."""
    chosen, away = [0], np.linalg.norm(points - points[0], axis=1)
    while len(chosen) < n:
        chosen.append(int(away.argmax()))
        away = np.minimum(away, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return points[chosen], away.max()


if __name__ == "__main__":
    model, _ = simlib.load_scene(self_collisions=True)
    generator, result = np.random.default_rng(0), {}
    for name in LINKS:
        result[name], holes = spread(surface(model, model.body(name).id, generator), POINTS)
        print(f"{name}: no point of the surface is more than {100 * holes:.1f} cm from a chosen one")
    np.savez_compressed(HERE / "link_points.npz", **{k: v.astype(np.float32) for k, v in result.items()})
