"""Constant-velocity Kalman filter for one bounding box.

State:        [cx, cy, a, h, vcx, vcy, va, vh]   a = width / height
Measurement:  [cx, cy, a, h]

Time is counted in ticks of 1/30 s, not in frames, so the same noise settings suit a 10 FPS
and a 30 FPS video: a longer gap between frames gives a proportionally larger uncertainty.
Velocities are in pixels per tick. Noise grows with box height, because a person close to the
camera moves more pixels than one far away. The state layout and the two
noise weights follow the DeepSORT paper (Wojke et al., 2017).
"""

import numpy as np

TICKS_PER_SECOND = 30.0
POSITION_WEIGHT = 1.0 / 20
VELOCITY_WEIGHT = 1.0 / 160

H = np.eye(4, 8)  # picks the four measured values out of the state


def initiate(measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start a filter from one box. Velocity is unknown, so it is 0 with a wide variance."""
    h = measurement[3]
    mean = np.concatenate([measurement, np.zeros(4)])
    p, v = 2 * POSITION_WEIGHT * h, 10 * VELOCITY_WEIGHT * h
    std = np.array([p, p, 1e-2, p, v, v, 1e-5, v])
    return mean, np.diag(std**2)


def predict(mean: np.ndarray, cov: np.ndarray, dt: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Move the state `dt` ticks ahead and grow its uncertainty."""
    F = np.eye(8)
    F[:4, 4:] = dt * np.eye(4)  # position += velocity * dt
    h = mean[3]
    p, v = POSITION_WEIGHT * h, VELOCITY_WEIGHT * h
    std = np.array([p, p, 1e-2, p, v, v, 1e-5, v])
    return F @ mean, F @ cov @ F.T + np.diag(std**2) * dt


def project(mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the box the filter expects to see, with its uncertainty."""
    p = POSITION_WEIGHT * mean[3]
    noise = np.diag(np.square([p, p, 1e-1, p]))
    return mean[:4], cov[:4, :4] + noise


def update(mean: np.ndarray, cov: np.ndarray, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correct the prediction with a matched detection."""
    expected, S = project(mean, cov)
    gain = np.linalg.solve(S, H @ cov).T  # K = P H^T S^-1
    return mean + gain @ (measurement - expected), cov - gain @ S @ gain.T


def squared_mahalanobis(mean: np.ndarray, cov: np.ndarray, measurements: np.ndarray) -> np.ndarray:
    """Distance from the prediction to each box, in units of the filter's own uncertainty."""
    expected, S = project(mean, cov)
    diff = (measurements - expected).T
    return np.sum(diff * np.linalg.solve(S, diff), axis=0)
