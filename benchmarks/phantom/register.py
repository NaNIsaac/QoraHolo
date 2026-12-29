"""Loading and registration for the measured phantom benchmark.

The rules are in docs/benchmarks/phantom-protocol.md. Volumes hold the index step from the
immersion oil in (x, y, z) order, sizes in µm, positions measured from the centre of the array.
A pose maps design positions to volume positions about the centre of the cell target: three
shifts (µm), three rotations (degrees, about x, y, z), three scales minus one.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

METHODS = ("GPSC", "MSBP-E", "MSBP-I")
WAVELENGTHS = ("633", "835")
CELL_BOX = (18.0, 18.0, 12.0)
UNIT = np.array([1, 1, 1, 2, 2, 2, 0.03, 0.03, 0.03])
SCALE_LIMIT = 0.12


@dataclass
class Volume:
    step: np.ndarray
    size: tuple[float, float, float]

    def positions(self, index: np.ndarray) -> np.ndarray:
        """Positions, (3, count), of voxel indices, (count, 3)."""
        centre = (np.array(self.step.shape) - 1) / 2
        return ((index - centre) * self.size).T.astype(np.float32)


def design(folder: Path) -> Volume:
    m = loadmat(folder / "Phantom3DRI.mat")
    dx = float(m["dx"][0, 0])
    return Volume((m["n_phantom"] - m["n_immersion"][0, 0]).astype(np.float32), (dx, dx, dx))


def published(folder: Path, wavelength: str, method: str) -> Volume:
    """A published volume with x and y swapped where the file has them the other way round."""
    m = loadmat(folder / f"{wavelength}nm_reconstruction_{method}.mat")
    dx = float(m["dx"][0, 0])
    dz = float(m["dz"][0, 0]) if "dz" in m else dx
    rec = m["REC"].astype(np.float32)
    # GPSC files hold the index with the oil as background, the others the step from the oil.
    if np.median(rec) > 1:
        rec -= np.median(rec)
    return Volume(rec if method == "GPSC" else rec.transpose(1, 0, 2), (dx, dx, dz))


def crop(volume: Volume, half) -> Volume:
    cut = []
    for h, s, n in zip(half, volume.size, volume.step.shape, strict=True):
        k = min(int(h / s), n // 2 - 1)
        cut.append(slice(n // 2 - k, n // 2 + k + n % 2))
    return Volume(volume.step[tuple(cut)], volume.size)


def blurred(volume: Volume, sigma: float) -> Volume:
    width = [sigma / s for s in volume.size]
    return Volume(ndimage.gaussian_filter(volume.step, width, truncate=3), volume.size)


def cell_target(truth: Volume, thickest_rod=1.3) -> tuple[Volume, np.ndarray]:
    """The central part of the design and the mask of the cell in it, holes filled.

    The cell is what is left of the printed parts after everything thinner than twice
    `thickest_rod` (µm) is worn away and the rest is grown back.
    """
    part = crop(truth, CELL_BOX)
    solid = ndimage.binary_closing(part.step > 1e-3, iterations=4)
    core = ndimage.distance_transform_edt(solid) * truth.size[0] > thickest_rod
    label, _ = ndimage.label(core)
    core = label == 1 + np.argmax(np.bincount(label.ravel())[1:])
    grown = ndimage.distance_transform_edt(~core) * truth.size[0] <= thickest_rod
    return part, ndimage.binary_fill_holes(grown & solid)


def sample(volume: Volume, points: np.ndarray) -> np.ndarray:
    index = [
        p / s + (n - 1) / 2 for p, s, n in zip(points, volume.size, volume.step.shape, strict=True)
    ]
    return ndimage.map_coordinates(volume.step, index, order=1, prefilter=False)


def move(points: np.ndarray, pose, mirror, centre) -> np.ndarray:
    turn = Rotation.from_euler("xyz", pose[3:6], degrees=True).as_matrix()
    matrix = (turn * (1 + np.asarray(pose[6:9])) * np.asarray(mirror)).astype(np.float32)
    shift = np.asarray(pose[:3], np.float32) + centre
    return matrix @ (points - centre[:, None]) + shift[:, None]


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-30))


class CellFit:
    """Fits the pose of volumes on the cell target, each blur level on its own random points."""

    levels = ((1.2, 5000, 2), (0.5, 9000, 2), (0.3, 15000, 2))

    def __init__(self, truth: Volume, mask: np.ndarray):
        grown = ndimage.binary_dilation(mask, iterations=10)
        rng = np.random.default_rng(0)
        index = np.argwhere(grown)
        self.centre = truth.positions(np.argwhere(mask)).mean(1)
        self.points, self.truth = [], []
        for sigma, count, _ in self.levels:
            p = truth.positions(index[rng.integers(len(index), size=count)])
            self.points.append(p)
            self.truth.append(sample(blurred(truth, sigma), p))

    def __call__(self, volume: Volume, start, mirror, scales=None):
        """The best pose and its NCC; `scales` (minus one), when given, stay fixed."""
        free = 9 if scales is None else 6
        pose = np.array(start, float)
        if scales is not None:
            pose[6:] = scales
        for (sigma, _, rounds), p, t in zip(self.levels, self.points, self.truth, strict=True):
            v = blurred(volume, sigma)

            def loss(q, v=v, p=p, t=t):
                full = np.r_[q * UNIT[:free], pose[free:]]
                over = np.maximum(abs(full[6:]) - SCALE_LIMIT, 0).sum()
                return 50 * over - ncc(t, sample(v, move(p, full, mirror, self.centre)))

            options = {"maxiter": rounds, "xtol": 5e-3, "ftol": 1e-5, "direc": np.eye(free) * 0.3}
            r = minimize(loss, pose[:free] / UNIT[:free], method="Powell", options=options)
            pose[:free] = r.x * UNIT[:free]
        return pose, -float(r.fun)
