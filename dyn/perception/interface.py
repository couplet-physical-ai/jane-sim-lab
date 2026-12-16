"""Tracker -> estimator interface: heatmap -> sub-pixel peak + 2x2 covariance + confidence per camera; two views ->
DLT triangulation -> 3-D position + 3x3 covariance (first-order propagation). The estimator (the hybrid stack's
EKF / UKF with drag and Magnus) consumes BallMeasurement records; a missing view is a dropout, never a guess."""
from dataclasses import dataclass
import numpy as np


@dataclass
class BallMeasurement:
    t_capture: float          # s, capture time (exposure end) of the frame pair
    xyz: np.ndarray           # (3,) station frame, m
    cov: np.ndarray           # (3, 3) m^2
    conf: float               # min of the two views' peak confidence
    n_views: int


def heat_peak(heat, thr=0.5, win=2):
    """heat: [H, W] probabilities. Returns (u, v, cov2, conf) or None. Sub-pixel by the heat-weighted centroid in a
    (2 win + 1)^2 window; covariance = weighted second moment + a quantization floor."""
    H, W = heat.shape
    k = int(np.argmax(heat))
    y, x = divmod(k, W)
    conf = float(heat[y, x])
    if conf < thr:
        return None
    y0, y1, x0, x1 = max(0, y - win), min(H, y + win + 1), max(0, x - win), min(W, x + win + 1)
    w = heat[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    s = w.sum()
    u, v = (w * xx).sum() / s, (w * yy).sum() / s
    cu, cv = (w * (xx - u) ** 2).sum() / s, (w * (yy - v) ** 2).sum() / s
    cuv = (w * (xx - u) * (yy - v)).sum() / s
    cov = np.array([[cu, cuv], [cuv, cv]]) + np.eye(2) / 12.0
    return u, v, cov, conf


def look_at(cam_pos, target, f, W, H):
    """3x4 projection matrix of a pinhole camera at cam_pos looking at target (z up), focal f px."""
    zc = np.asarray(target, float) - cam_pos
    zc /= np.linalg.norm(zc)
    xc = np.cross(zc, [0, 0, 1.0])
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    Rm = np.stack([xc, yc, zc])
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    return K @ np.hstack([Rm, -Rm @ np.asarray(cam_pos, float)[:, None]])


def project(P, X):
    x = P @ np.append(X, 1.0)
    return x[:2] / x[2]


def triangulate(P1, P2, uv1, uv2, cov1, cov2):
    """Linear (DLT) triangulation; covariance by first-order propagation of the pixel covariances."""
    def solve(a, b):
        A = np.stack([a[0] * P1[2] - P1[0], a[1] * P1[2] - P1[1], b[0] * P2[2] - P2[0], b[1] * P2[2] - P2[1]])
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        return X[:3] / X[3]
    X = solve(uv1, uv2)
    J = np.zeros((3, 4))
    z = np.concatenate([uv1, uv2])
    for i in range(4):
        dz = np.zeros(4)
        dz[i] = 1e-3
        zp = z + dz
        J[:, i] = (solve(zp[:2], zp[2:]) - X) / 1e-3
    C = np.zeros((4, 4))
    C[:2, :2], C[2:, 2:] = cov1, cov2
    return X, J @ C @ J.T


# The ball-camera apparatus proposed in training-loop.md 2.4 (two fixed cameras, front-left and front-right).
APPARATUS = {"W": 640, "H": 480, "f": 560.0,
             "cams": [((-0.6, 1.3, 0.9), (0.6, 0.0, 0.25)), ((-0.6, -1.3, 0.9), (0.6, 0.0, 0.25))]}


def apparatus_projections():
    A = APPARATUS
    return [look_at(np.array(p), t, A["f"], A["W"], A["H"]) for p, t in A["cams"]]
