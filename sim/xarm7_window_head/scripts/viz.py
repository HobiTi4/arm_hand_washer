"""Offscreen MuJoCo pictures with overlays (frames, lines, points) for PR images and system tests.

Renders with EGL (no display needed, works in the arm-ros container). MuJoCo allows one Renderer per process:
create one SceneRenderer and reuse it for every view. Import this module before mujoco (it selects EGL), or set
MUJOCO_GL=egl yourself.

    r = SceneRenderer(model)
    img = r.render(data, VIEW_FRONT, [frame(p, R), polyline(corners, closed=True)])
    save_png("out.png", [img], ["title"])
"""
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

# Free-camera views of scene_window.xml: lookat [m], distance [m], azimuth / elevation [deg]. The camera looks along
# (cos az, sin az) in the world xy plane: azimuth 0 looks along +x, from the arm's side towards the glass.
VIEW_FRONT = dict(lookat=(0.3, 0.0, 1.35), distance=2.2, azimuth=-35.0, elevation=-20.0)   # arm and glass, oblique
VIEW_SIDE = dict(lookat=(0.3, 0.0, 1.35), distance=2.0, azimuth=90.0, elevation=-5.0)     # from the side (-y)
VIEW_GLASS = dict(lookat=(0.55, 0.0, 1.45), distance=1.7, azimuth=0.0, elevation=-10.0)   # the glass from behind the arm


class SceneRenderer:
    def __init__(self, model, width=960, height=720):
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.renderer = mujoco.Renderer(model, height, width)

    def render(self, data, view=VIEW_FRONT, overlays=()):
        """RGB image of `data` from a free camera `view`, with overlay callables (see frame/polyline/point) drawn on top."""
        cam = mujoco.MjvCamera()
        cam.lookat[:] = view["lookat"]
        cam.distance, cam.azimuth, cam.elevation = view["distance"], view["azimuth"], view["elevation"]
        self.renderer.update_scene(data, cam)
        for draw in overlays:
            draw(self.renderer.scene)
        return self.renderer.render()

    def close(self):
        """Free the GL context now (at interpreter exit EGL may already be gone and print errors)."""
        self.renderer.close()


def _add(scene, gtype, rgba, a, b=None, radius=0.004):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, np.float32))
    if b is None:
        g.size[:] = radius
        g.pos[:] = a
    else:
        mujoco.mjv_connector(g, gtype, radius, np.asarray(a, float), np.asarray(b, float))
    scene.ngeom += 1


def line(a, b, rgba=(1, 0.5, 0, 1), radius=0.004):
    return lambda scene: _add(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba, a, b, radius)


def polyline(points, rgba=(1, 0.5, 0, 1), radius=0.004, closed=False):
    pts = np.asarray(points, float)
    segs = list(zip(pts[:-1], pts[1:], strict=True)) + ([(pts[-1], pts[0])] if closed else [])
    return lambda scene: [_add(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba, a, b, radius) for a, b in segs]


def point(p, rgba=(1, 0, 0, 1), radius=0.012):
    return lambda scene: _add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, rgba, p, radius=radius)


def frame(p, R, length=0.15, radius=0.006):
    """Axes of a frame: x red, y green, z blue."""
    p, R = np.asarray(p, float), np.asarray(R, float)
    cols = [(1, 0, 0, 1), (0, 0.8, 0, 1), (0, 0.3, 1, 1)]
    return lambda scene: [_add(scene, mujoco.mjtGeom.mjGEOM_ARROW, cols[i], p, p + length * R[:, i], radius) for i in range(3)]


def to_world(data, points, body="link_base"):
    """Points (..., 3) in the frame of `body` -> world."""
    b = data.body(body)
    return np.asarray(points, float) @ b.xmat.reshape(3, 3).T + b.xpos


def save_png(path, images, titles=None, suptitle=None):
    """Images side by side, with optional titles, as one PNG."""
    n = len(images)
    h, w = images[0].shape[:2]
    fig, axes = plt.subplots(1, n, figsize=(6.4 * n, 6.4 * h / w + 0.9), squeeze=False)   # + room for the titles
    for i, (ax, img) in enumerate(zip(axes[0], images, strict=True)):
        ax.imshow(img)
        ax.axis("off")
        if titles:
            ax.set_title(titles[i], fontsize=11)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
