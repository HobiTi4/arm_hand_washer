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
    x, lab = train.warp(rgb, label, None, rng)          # a picture from the arm: turned by 180 deg at most
    assert (lab != classes.IGNORE).float().mean() > 0.9
    y = train.photometric(x[None].repeat(4, 1, 1, 1), rng)
    assert y.shape == (4, *x.shape) and 0 <= y.min() and y.max() <= 1


def test_head_sees_the_far_edges_of_a_blank_surface():
    head = train.Head(8, 16, 4, len(classes.NAMES)).eval()
    features = {"early": torch.zeros(1, 4, 90, 160), "low": torch.zeros(1, 8, 45, 80), "high": torch.randn(1, 16, 23, 40)}
    old = train.LRASPPHead.forward(head, features)
    with torch.no_grad():
        assert torch.allclose(head(features), torch.nn.functional.interpolate(old, size=(90, 160), mode="bilinear"), atol=1e-6)

        torch.nn.init.ones_(head.context[-1].weight)
        torch.nn.init.zeros_(head.scale[1].weight)      # without the mean over the whole picture
        before = head(features)
        features["high"][0, :, 11, 2] += 5              # something at the left border, 1/16 of the resolution
        changed = (head(features) - before).abs().amax(1)[0]
    assert (changed[:, 110:] > 0).any() and not (changed[:, 135:] > 0).any()        # felt 28 cells = 450 px away, no further


def test_exported_scores_are_free_of_the_loss_weights():
    logits = torch.zeros(1, len(classes.NAMES), 2, 2)
    logits[:, classes.BOARD_FRAME] = 0.9 * np.log(train.WEIGHT[classes.BOARD_FRAME])        # ahead only because of its weight
    out = train.Logits(lambda x: {"out": x})(logits)
    assert out.shape == logits.shape and not (out.argmax(1) == classes.BOARD_FRAME).any()


@pytest.mark.parametrize("private", [False, True])
def test_batches_mix_the_sources_that_are_there(private):
    rows = [{"source": s, "kind": k} for s, (_, kinds) in train.BATCH.items() for k in kinds for _ in range(3) if private or s != "robot"]
    first = next(train.batches(rows, np.random.default_rng(0)))
    count = {s: sum(rows[i]["source"] == s for i in first) for s in train.BATCH}
    assert count == {s: n if private or s != "robot" else 0 for s, (n, _) in train.BATCH.items()}
