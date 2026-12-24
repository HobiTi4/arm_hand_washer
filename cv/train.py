#!/usr/bin/env python3
"""Trains the window / whiteboard segmentation model on data/cv and exports it to ONNX. Runs in a pytorch container (see README.md).

    python cv/train.py train  --out data/cv/models/run1 --steps 10000     # continues from <out>/last.pt after a stop
    python cv/train.py export --out data/cv/models/run1 --onnx surface_seg.onnx

LR-ASPP on MobileNetV3-Large from torchvision (BSD) with a slightly larger head, starting from its COCO weights. Every batch mixes the sources.
Two workers only decode the files, the GPU does the augmentation. <out>/best.pt is the best checkpoint on the val pictures; the
test pictures are never touched here.
"""
import argparse, math, time
from pathlib import Path

import evaluate
import numpy as np
import torch
import torch.nn.functional as F
from classes import BOARD, HEIGHT, IGNORE, MEAN, NAMES, STD, WIDTH, WINDOW, preprocess
from torchvision.io import ImageReadMode, decode_jpeg, decode_png, read_file
from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large
from torchvision.models.segmentation.lraspp import LRASPPHead

ROOT = Path(__file__).resolve().parents[1]
BATCH = {                       # source: pictures of it in every batch, how often each kind is drawn
    "synth": (5, {"window": 0.35, "board": 0.35, "both": 0.15, "none": 0.15}),
    "arm": (3, {"window": 0.5, "board": 0.5}),
    "real": (6, {"window": 0.36, "board": 0.39, "none": 0.25}),
    "robot": (2, {"window": 1.0}),      # private; few pictures of two places, more of them would only be learned by heart
}

# What the model may answer for each label without a loss: real photos do not say which part is the frame. On a real photo of a board
# an unlabelled window may be in view, so its background is only "not a board".
NOT_BOARD, UNSURE_BACKGROUND = 12, 13
ALLOWED = {0: (0,), 1: (1,), 2: (2,), 3: (3,), 4: (4,), WINDOW: (1, 2), BOARD: (3, 4), NOT_BOARD: (0, 1, 2), UNSURE_BACKGROUND: (0,)}
WEIGHT = {1: 1.5, 3: 3.0}       # the others 1: frames are few pixels
Q = 0.5                         # for UNSURE_BACKGROUND


def loss_of(logits, label):
    """Weighted mean of -log(p) over the pixels that are not IGNORE, p = the sum of the probabilities of the allowed classes.

    UNSURE_BACKGROUND, the background of real photos of windows, often holds more windows that nobody labelled. Its loss is
    (1 - p^Q) / Q ("generalized cross entropy"): the surer the model is against the label, the less the label pulls (p^Q times).
    """
    logp = F.log_softmax(logits.float(), 1)
    total = weights = 0.0
    for value, classes in ALLOWED.items():
        mask, weight = label == value, WEIGHT.get(value, 1.0)
        picked = logp[:, classes[0]] if len(classes) == 1 else torch.logsumexp(logp[:, list(classes)], 1)
        loss = (1 - torch.exp(Q * picked)) / Q if value == UNSURE_BACKGROUND else -picked
        total = total + weight * (loss * mask).sum()
        weights = weights + weight * mask.sum()
    return total / weights.clamp(min=1)


# ---- pictures

class Pictures(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        label = decode_png(read_file(str(r["label"])))[0]
        if r["source"] == "real" and r["kind"] != "none":
            label[label == 0] = NOT_BOARD if r["kind"] == "board" else UNSURE_BACKGROUND
        return decode_jpeg(read_file(str(r["image"])), mode=ImageReadMode.RGB), label, None if r["source"] == "arm" else evaluate.target_box(label)


def batches(rows, rng):
    """Endless lists of indices into `rows`, mixed as in BATCH; a source without pictures is left out."""
    mix = {s: b for s, b in BATCH.items() if any(r["source"] == s for r in rows)}
    groups = {(s, k): [i for i, r in enumerate(rows) if (r["source"], r["kind"]) == (s, k)] for s, (_, kinds) in mix.items() for k in kinds}
    while True:
        yield [int(rng.choice(groups[s, rng.choice(list(kinds), p=list(kinds.values()))])) for s, (n, kinds) in mix.items() for _ in range(n)]


def warp(rgb, label, box, rng):
    """One random camera view of a picture: any roll, zoomed, shifted, mirrored, a little perspective. -> rgb 0..1, label.

    Half of the views are framed on `box`, the window or board (evaluate.target_box), which is then 0.6-1.8 x as large as the view:
    on the arm the camera is so close that a surface fills the picture, but in the photos and the synthetic pictures that is rare.
    box = None: a picture from the arm itself. It stays about as it is, or is turned by 180 deg.
    Outside the picture the rgb is one random colour and the label IGNORE.
    """
    h, w = label.shape
    cover = max(WIDTH / w, HEIGHT / h)
    # scale = model pixels per picture pixel; x0, y0 = the picture point in the middle of the view, always inside the picture
    angle = rng.uniform(0, 2 * math.pi)
    if box is None:
        scale, x0, y0, angle = cover * rng.uniform(1, 1.15), w / 2, h / 2, rng.choice((0, math.pi)) + rng.normal(0, 0.05)
    elif rng.random() < 0.5:
        size = math.sqrt((box[2] - box[0]) * (box[3] - box[1]))
        scale = min(4 * cover, math.exp(rng.uniform(math.log(0.6), math.log(1.8))) * WIDTH / size)
        x0, y0 = rng.uniform(box[0], box[2]), rng.uniform(box[1], box[3])
    else:
        scale = cover * math.exp(rng.uniform(math.log(0.8), math.log(2.5)))
        x0, y0 = (side / 2 + rng.uniform(-1, 1) * max(0.0, side / 2 - 0.35 * HEIGHT / scale) for side in (w, h))
    rgb = rgb[None].float() / 255
    if scale < 0.8:                                                         # shrink first, sampling alone would alias
        rgb = F.interpolate(rgb, scale_factor=scale, mode="bilinear", antialias=True)
    stretch, flip = math.exp(rng.normal(0, 0.1)), rng.choice((-1, 1))
    c, s = math.cos(angle) / scale, math.sin(angle) / scale
    v, u = torch.meshgrid(torch.arange(HEIGHT, device=rgb.device) + 0.5, torch.arange(WIDTH, device=rgb.device) + 0.5, indexing="ij")
    u, v = (u - WIDTH / 2) * stretch * flip, (v - HEIGHT / 2) / stretch
    p = 1 + (rng.uniform(-0.25, 0.25) * u + rng.uniform(-0.25, 0.25) * v) / (WIDTH / 2)
    x, y = x0 + (c * u - s * v) / p, y0 + (s * u + c * v) / p
    grid = torch.stack((2 * x / w - 1, 2 * y / h - 1), -1)[None].float()
    lab = F.grid_sample(label[None, None].float() + 1, grid, mode="nearest", align_corners=False)[0, 0].long() - 1      # -1 outside
    fill = torch.tensor(rng.uniform(0, 1, 3), device=rgb.device, dtype=torch.float32)[:, None, None]
    out = F.grid_sample(rgb, grid, mode="bilinear", padding_mode="border", align_corners=False)[0]
    return torch.where(lab < 0, fill, out), torch.where(lab < 0, IGNORE, lab)


def photometric(x, rng):
    """Defocus and motion blur, light and shadow, exposure, white balance, saturation, contrast, noise; one setting per picture.

    x: (n, 3, h, w) 0..1.
    """
    n = len(x)

    def draw(lo, hi, *shape):
        return torch.tensor(rng.uniform(lo, hi, (n, *shape)), device=x.device, dtype=torch.float32)

    # blur: a gaussian that is wider in one direction, for half of the pictures
    r = torch.arange(-5, 6, device=x.device, dtype=torch.float32)
    ky, kx = torch.meshgrid(r, r, indexing="ij")
    a, wide = draw(0, math.pi, 1, 1), 0.3 + draw(0, 1, 1, 1) ** 2 * 3.5
    narrow = 0.3 + (wide - 0.3) * draw(0, 1, 1, 1)
    along, across = kx * a.cos() + ky * a.sin(), ky * a.cos() - kx * a.sin()
    k = torch.exp(-0.5 * ((along / wide) ** 2 + (across / narrow) ** 2))
    k = (k / k.sum((1, 2), keepdim=True)).repeat_interleave(3, 0)[:, None]
    blurred = F.conv2d(F.pad(x, (5, 5, 5, 5), mode="replicate").flatten(0, 1)[None], k, groups=3 * n)[0].view_as(x)
    x = torch.where(draw(0, 1, 1, 1, 1) < 0.5, blurred, x)

    light = F.interpolate(draw(-1, 1, 1, 3, 5) * draw(0, 0.8, 1, 1, 1), size=x.shape[-2:], mode="bicubic")       # sun, lamps, shadows
    x = x.clamp(1e-3, 1) ** torch.exp(draw(-0.4, 0.4, 1, 1, 1))
    x = x * torch.exp(light + draw(-0.6, 0.5, 1, 1, 1) + draw(-0.2, 0.2, 3, 1, 1))
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * draw(0.2, 1.4, 1, 1, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = mean + (x - mean) * draw(0.6, 1.3, 1, 1, 1)
    x = x + torch.randn_like(x) * draw(0, 1, 1, 1, 1) ** 2 * 0.08
    return x.clamp(0, 1)


# ---- model

def convolution(channels, out, size=3, dilation=1, groups=1):
    return [torch.nn.Conv2d(channels, out, size, padding=dilation * (size // 2), dilation=dilation, groups=groups, bias=False),
            torch.nn.BatchNorm2d(out), torch.nn.ReLU()]


class Head(LRASPPHead):
    """The LR-ASPP head with two additions, both corrections that start at zero:

    - context: dilated convolutions, +-450 px. Close up a blank board or window fills the view and only its far edges tell what
      it is; the original head sees little more than the surroundings of a pixel and the mean of the whole picture.
    - refine: the classes once more at 1/4 of the resolution (instead of 1/8) with the early features, for thin frames and exact edges.
    """
    def __init__(self, low, high, early, classes, channels=128):
        super().__init__(low, high, classes, channels)
        self.context = torch.nn.Sequential(*(layer for d in (3, 7, 18) for layer in (
            *convolution(channels, channels, dilation=d, groups=channels), *convolution(channels, channels, 1))),
            torch.nn.Conv2d(channels, channels, 1))
        self.refine = torch.nn.Sequential(*convolution(early + classes, 32), torch.nn.Conv2d(32, classes, 1))
        for last in (self.context[-1], self.refine[-1]):
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)

    def forward(self, features):
        def enlarge(x, like):
            return F.interpolate(x, size=features[like].shape[-2:], mode="bilinear", align_corners=False)

        x = self.cbr(features["high"]) * self.scale(features["high"])
        x = self.low_classifier(features["low"]) + self.high_classifier(enlarge(x + self.context(x), "low"))
        x = enlarge(x, "early")
        return x + self.refine(torch.cat((features["early"], x), 1))


def build():
    """The model with torchvision's weights; only the layers that depend on our classes and the additions of Head are new."""
    model = lraspp_mobilenet_v3_large(weights=LRASPP_MobileNet_V3_Large_Weights.DEFAULT)
    model.backbone.return_layers["3"] = "early"         # 1/4 of the resolution, next to 4 = "low" (1/8) and 16 = "high" (1/16)
    old, channels = model.classifier, [model.backbone[k].out_channels for k in ("4", "16", "3")]
    model.classifier = Head(*channels, len(NAMES))
    model.classifier.cbr, model.classifier.scale = old.cbr, old.scale
    return model


class Logits(torch.nn.Module):
    """What is measured and exported: the scores without the bias of WEIGHT, which makes the frames too thick (boards 15 mm too small)."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("bias", torch.tensor([math.log(WEIGHT.get(c, 1.0)) for c in range(len(NAMES))])[:, None, None])

    def forward(self, image):
        return self.model(image)["out"] - self.bias


# ---- training

def torch_predictor(model):
    model = Logits(model).cuda().eval()

    @torch.inference_mode()
    def predict(rgb):
        with torch.autocast("cuda", torch.bfloat16):
            out = model(torch.from_numpy(preprocess(rgb)).cuda())
        return out[0].argmax(0).byte().cpu().numpy()
    return predict


def validate(model, data):
    """Numbers on the val pictures, each at its own fixed random roll, every second one close. "score" chooses the checkpoint."""
    rng, exact = np.random.default_rng(0), {}
    for s in ("synth", "real", "arm", "robot"):
        if not evaluate.available(data, s):
            continue
        rows = evaluate.load(data, s, "val")
        views = [(180 * (n % 2), False) if s == "arm" else (rng.uniform(0, 360), rng.random() < 0.5) for n in range(len(rows))]
        c, pictures = evaluate.measure(torch_predictor(model), rows, views)
        if s == "real":
            photos = evaluate.summary(pictures)
        else:
            exact[s] = c
    out = {f"{s} {n}": v for s, c in exact.items() for n, v in zip(NAMES, evaluate.iou(c), strict=True)}
    return {"score": np.mean([evaluate.mean_iou(c) for c in exact.values()] + [photos["window IoU"], photos["board IoU"]])} | out | photos


def save(checkpoint, path):
    """All or nothing: training can be killed at any time."""
    torch.save(checkpoint, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def train(out, data, steps, lr, val_every, start):
    out.mkdir(parents=True, exist_ok=True)
    model = build().cuda().to(memory_format=torch.channels_last)
    if start:
        model.load_state_dict(torch.load(start, weights_only=True)["model"])
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999), use_buffers=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=steps, pct_start=0.05)
    step = best = 0
    if (out / "last.pt").exists():
        c = torch.load(out / "last.pt", weights_only=True)
        for name, thing in (("model", model), ("ema", ema), ("optimizer", optimizer), ("schedule", schedule)):
            thing.load_state_dict(c[name])
        step, best = c["step"], c["best"]
        print(f"continuing at step {step}", flush=True)

    def report(name):
        v = validate(ema.module, data)
        print(f"{name} " + "  ".join(f"{k} {n:.3f}" for k, n in v.items()), flush=True)
        return v

    if start and not step:
        report("val before")
    rows = [r for s in BATCH if evaluate.available(data, s) for r in evaluate.load(data, s, "train")]
    rng = np.random.default_rng(step)
    loader = torch.utils.data.DataLoader(Pictures(rows), batch_sampler=batches(rows, rng), num_workers=2, collate_fn=list,
                                         prefetch_factor=3)
    started, losses = time.time(), []
    for pictures in loader:
        model.train()
        views = [warp(rgb.cuda(non_blocking=True), label.cuda(non_blocking=True), box, rng) for rgb, label, box in pictures]
        x = photometric(torch.stack([v[0] for v in views]), rng)
        x = (x - torch.tensor(MEAN, device="cuda")[:, None, None]) / torch.tensor(STD, device="cuda")[:, None, None]
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x.to(memory_format=torch.channels_last))["out"]
        loss = loss_of(logits, torch.stack([v[1] for v in views]))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        ema.update_parameters(model)
        losses.append(loss.detach())
        step += 1
        if step % 200 == 0:
            print(f"step {step}  loss {torch.stack(losses).mean():.4f}  {time.time() - started:.0f} s", flush=True)
            losses = []
        if step % val_every == 0 or step == steps:
            v = report("val")
            if v["score"] > best:
                best = float(v["score"])
                save({"model": ema.module.state_dict(), "step": step, "val": {k: float(n) for k, n in v.items()}}, out / "best.pt")
        if step % 300 == 0 or step == steps:
            save({"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                  "schedule": schedule.state_dict(), "step": step, "best": best}, out / "last.pt")
        if step >= steps:
            break


# ---- export

def export(out, onnx):
    """<out>/best.pt -> ONNX: input "image" 1 x 3 x 360 x 640 (classes.preprocess), output "logits" 1 x 5 x 360 x 640."""
    import onnxruntime
    c = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    model = build()
    model.load_state_dict(c["model"])
    model = Logits(model).eval()
    x = torch.randn(1, 3, HEIGHT, WIDTH, generator=torch.Generator().manual_seed(0))
    torch.onnx.export(model, (x,), str(onnx), input_names=["image"], output_names=["logits"], dynamo=True, external_data=False)
    session = onnxruntime.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    got = session.run(None, {"image": x.numpy()})[0]
    with torch.inference_mode():
        want = model(x).numpy()
    print(f"step {c['step']}, val {c['val']}\n{onnx}: output {got.shape}, largest difference from torch {abs(got - want).max():.1e}")
    assert got.shape == (1, len(NAMES), HEIGHT, WIDTH) and abs(got - want).max() < 1e-2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("train", "export"))
    ap.add_argument("--out", type=Path, required=True, help="folder of the checkpoints")
    ap.add_argument("--data", type=Path, default=ROOT / "data/cv")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--start", type=Path, help="checkpoint (best.pt) to start from, e.g. to go on with new photos")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--onnx", type=Path, default=ROOT / "ros_ws/src/window_washer/models/surface_seg.onnx")
    a = ap.parse_args()
    if a.what == "train":
        train(a.out, a.data, a.steps, a.lr, a.val_every, a.start)
    else:
        export(a.out, a.onnx)
