"""Loss and augmentation of cv/train.py. torch is only in the training container: how to run this there is in cv/README.md."""
import classes
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import train  # noqa: E402


def loss(probabilities, label):
    """Loss of one pixel."""
    return float(train.loss_of(torch.tensor(probabilities).log()[None, :, None, None], torch.tensor([[[label]]])))


def test_real_labels_accept_frame_and_surface():
    p = [0.1, 0.3, 0.4, 0.05, 0.15]
    assert loss(p, classes.WINDOW_FRAME) == pytest.approx(-np.log(0.3), abs=1e-4)
    assert loss(p, classes.WINDOW) == pytest.approx(-np.log(0.7), abs=1e-4)
    assert loss(p, classes.BOARD) == pytest.approx(-np.log(0.2), abs=1e-4)
    assert loss(p, train.NOT_BOARD) == pytest.approx(-np.log(0.8), abs=1e-4)
    assert loss(p, classes.IGNORE) == 0


def test_unsure_background_pulls_less_when_the_model_sees_a_window():
    def pull(label):
        logits = torch.tensor([0, 0, 6.0, 0, 0])[None, :, None, None].requires_grad_()      # sure that it is glass
        train.loss_of(logits, torch.tensor([[[label]]])).backward()
        return float(logits.grad.abs().max())

    assert 0 < pull(train.UNSURE_BACKGROUND) < 0.2 * pull(classes.BACKGROUND)


def test_warp_moves_picture_and_label_together():
    rng = np.random.default_rng(0)
    label = torch.zeros(768, 1024, dtype=torch.uint8)
    label[200:500, 300:800] = classes.BOARD
    rgb = (label == classes.BOARD)[None].repeat(3, 1, 1).to(torch.uint8) * 255
    seen = 0
    for _ in range(20):
        x, lab = train.warp(rgb, label, (300, 200, 800, 500), rng)
        assert x.shape == (3, classes.HEIGHT, classes.WIDTH) and lab.shape == x.shape[1:]
        inside = lab != classes.IGNORE
        assert set(lab.unique().tolist()) <= {0, classes.BOARD, classes.IGNORE}
        assert ((x[0] > 0.5) == (lab == classes.BOARD))[inside].float().mean() > 0.985
        seen += bool((lab == classes.BOARD).any())
    assert seen > 15
    y = train.photometric(x[None].repeat(4, 1, 1, 1), rng)
    assert y.shape == (4, *x.shape) and 0 <= y.min() and y.max() <= 1
