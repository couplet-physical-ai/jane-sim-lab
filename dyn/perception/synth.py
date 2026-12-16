"""Synthetic ball images for the tracker CNN: a small ball moving along a ballistic image path over randomized
backgrounds (gradients, low-frequency texture, clutter rectangles, static round distractors), random lighting / gamma,
motion blur over a random exposure, sensor noise. Three consecutive frames per sample (motion is the cue for a small
fast ball, as TrackNet). Labels are exact: the ball centre in the LAST frame at the end of its exposure, a visible flag,
the blur length in pixels.

This is the START generator (procedural 2-D). The production data are renders of the ball-camera apparatus in the
trainer's batch renderer and the lab world (training-loop.md 2.4), with the same label format.
"""
import numpy as np

BALL_COLORS = np.array([[0.95, 0.95, 0.92], [1.0, 0.55, 0.1], [0.95, 0.9, 0.2]])


def _smooth_noise(rng, H, W, cells):
    g = rng.uniform(0, 1, (cells + 1, cells + 1))
    ys, xs = np.linspace(0, cells, H), np.linspace(0, cells, W)
    y0, x0 = np.floor(ys).astype(int).clip(0, cells - 1), np.floor(xs).astype(int).clip(0, cells - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    a, b = g[y0][:, x0], g[y0][:, x0 + 1]
    c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def background(rng, H, W):
    img = np.empty((H, W, 3))
    yy, xx = np.mgrid[0:H, 0:W]
    for ch in range(3):
        img[..., ch] = rng.uniform(0.1, 0.7) + rng.uniform(-0.3, 0.3) * xx / W + rng.uniform(-0.3, 0.3) * yy / H
    img += 0.25 * (_smooth_noise(rng, H, W, rng.integers(3, 12))[..., None] - 0.5) * rng.uniform(0.3, 1.5, 3)
    for _ in range(rng.integers(0, 8)):                      # clutter: rectangles (fixtures, tools, edges)
        h, w = rng.integers(3, H // 2), rng.integers(3, W // 2)
        y, x = rng.integers(0, H - h), rng.integers(0, W - w)
        img[y:y + h, x:x + w] = rng.uniform(0, 1, 3)
    for _ in range(rng.integers(0, 3)):                      # static round distractors (not moving: motion separates)
        r = rng.uniform(1.5, 6)
        cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        a = np.clip(r + 0.5 - np.hypot(yy - cy, xx - cx), 0, 1)[..., None]
        img = img * (1 - a) + a * BALL_COLORS[rng.integers(0, 3)]
    return img


def render_sample(rng, H=96, W=128, p_absent=0.1):
    """Returns (frames uint8 [9, H, W], label dict)."""
    bg = background(rng, H, W)
    gain, gamma = rng.uniform(0.6, 1.4), rng.uniform(0.7, 1.4)
    r = rng.uniform(1.5, 5.0)
    color = np.clip(BALL_COLORS[rng.integers(0, 3)] + rng.normal(0, 0.05, 3), 0, 1)
    speed = rng.uniform(0, 12.0)                             # px per frame
    ang = rng.uniform(0, 2 * np.pi)
    v = speed * np.array([np.cos(ang), np.sin(ang)])         # (x, y) px/frame
    acc = np.array([0.0, rng.uniform(0, 1.0)])               # image-space gravity
    expo = rng.uniform(0.3, 1.0)                             # exposure as a fraction of the frame period
    p_end = np.array([rng.uniform(-0.05 * W, 1.05 * W), rng.uniform(-0.05 * H, 1.05 * H)])
    absent = rng.uniform() < p_absent
    yy, xx = np.mgrid[0:H, 0:W]
    frames = []
    for f in (2, 1, 0):                                      # oldest first; frame 0 = current
        img = bg.copy()
        if not absent:
            a = np.zeros((H, W))
            for s in np.linspace(0, expo, 8):                # 8 sub-positions over the exposure = motion blur
                tt = f + s
                c = p_end - v * tt + 0.5 * acc * tt * tt
                a += np.clip(r + 0.5 - np.hypot(xx - c[0], yy - c[1]), 0, 1)
            a = (a / 8.0)[..., None]
            shade = 0.75 + 0.25 * np.clip(1 - np.hypot(xx - p_end[0] + r / 3, yy - p_end[1] + r / 3) / (r + 1e-6), 0, 1)
            img = img * (1 - a) + a * color * shade[..., None]
        img = np.clip(img * gain, 0, 1) ** gamma
        img = img + rng.normal(0, rng.uniform(0.005, 0.03), img.shape)
        frames.append(np.clip(img * 255, 0, 255).astype(np.uint8).transpose(2, 0, 1))
    visible = (not absent) and (0 <= p_end[0] < W) and (0 <= p_end[1] < H)
    return np.concatenate(frames, 0), {"u": p_end[0], "v": p_end[1], "visible": visible,
                                       "blur": speed * expo, "radius": r}


def make_set(seed, n, H=96, W=128):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 9, H, W), np.uint8)
    Y = np.zeros((n, 5), np.float32)                         # u, v, visible, blur, radius
    for i in range(n):
        X[i], lab = render_sample(rng, H, W)
        Y[i] = [lab["u"], lab["v"], lab["visible"], lab["blur"], lab["radius"]]
    return X, Y


def heat_target(Y, H, W, sigma=1.5):
    yy, xx = np.mgrid[0:H, 0:W]
    d2 = (xx[None] - Y[:, 0, None, None]) ** 2 + (yy[None] - Y[:, 1, None, None]) ** 2
    return (np.exp(-d2 / (2 * sigma ** 2)) * Y[:, 2, None, None]).astype(np.float32)
