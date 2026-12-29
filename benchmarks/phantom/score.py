"""Scores of the published volumes and of our own on the cell of the measured phantom.

    python score.py <data folder> <output folder> 633 [--fit-poses]

Own volumes are the files `<output folder>/633_*.npy` that first_order.py and multi_slice.py leave:
the index step from the oil, order (z, axis 0, axis 1) of the projections, voxel = their pixel.
The rules are in docs/benchmarks/phantom-protocol.md. The poses in poses.json are those of
fit_poses(), which --fit-poses runs again.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import register as R
from scipy import ndimage
from scipy.io import loadmat
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REFERENCE = "MSBP-E"
POSES = Path(__file__).with_name("poses.json")
# The 835 nm files run the other way along y than the design.
MIRROR = {"633": (1, 1, 1), "835": (1, -1, 1)}
# Shifts (µm), rotations (degrees) and scales minus one that the pose fits start from. The lateral
# shifts were read from the barcodes of the volumes, the rest from coarse searches.
STARTS = {
    "633": (-0.34, 3.22, 4.02, 0, 0.37, 2.29, -0.033, -0.022, -0.016),
    "835": (-0.8, 0.7, 1.9, 0.2, 0.6, -0.4, -0.07, -0.07, -0.07),
}
BLOCK = (34, 34, 24)
GAP = 0.5
MEASURES = ("S1", "contrast", "NCC", "NCC inside")


@dataclass
class Truth:
    """The design at the points of the cell and of the gap around it."""

    points: np.ndarray
    centre: np.ndarray
    step: np.ndarray
    cell: np.ndarray
    nucleus: np.ndarray
    lines: np.ndarray
    changed: dict[str, np.ndarray]


def largest(mask: np.ndarray) -> np.ndarray:
    label, _ = ndimage.label(mask)
    return label == 1 + np.argmax(np.bincount(label.ravel())[1:])


def read_truth(data: Path) -> Truth:
    part, cell = R.cell_target(R.design(data))
    voxel = part.size[0]
    region = ndimage.distance_transform_edt(~cell) * voxel <= GAP
    step = part.step * cell
    nucleus = ndimage.binary_fill_holes(largest(cell & (abs(part.step - 0.015) < 0.0012)))
    inner = ndimage.binary_erosion(cell, iterations=6)
    lines = ndimage.binary_opening(cell & (part.step < 0.004) & inner, iterations=2)
    lines = ndimage.binary_closing(lines, iterations=6) & cell
    slope = np.sqrt(sum(g**2 for g in np.gradient(step, voxel)))
    changed = {
        "thicker": step + 0.05 * slope,
        "thinner": step - 0.05 * slope,
        "index up": step + 5e-4 * cell,
        "index down": step - 5e-4 * cell,
    }
    for axis, name in enumerate("xyz"):
        changed[f"+{name}"] = np.roll(step, 1, axis)
        changed[f"-{name}"] = np.roll(step, -1, axis)
    return Truth(
        part.positions(np.argwhere(region)),
        part.positions(np.argwhere(cell)).mean(1),
        step[region],
        cell[region],
        nucleus[region],
        lines[region],
        {k: v[region] for k, v in changed.items()},
    )


def flipped(volume: R.Volume, half) -> R.Volume:
    """The central part, turned to the direction of the design along the optical axis."""
    part = R.crop(volume, half)
    step = np.ascontiguousarray(part.step[:, :, ::-1], dtype=np.float32)
    return R.Volume(step, part.size)


def load(data: Path, out: Path, wavelength: str, name: str, half=BLOCK) -> R.Volume:
    if name in R.METHODS:
        return flipped(R.published(data, wavelength, name), half)
    sinogram = data / f"{wavelength}nm_Sinogram.mat"
    pixel = float(loadmat(sinogram, variable_names=["dx"])["dx"][0, 0])
    step = np.load(out / f"{wavelength}_{name}.npy", mmap_mode="r").transpose(2, 1, 0)
    return flipped(R.Volume(step, (pixel,) * 3), half)


def fit_pose(data: Path, wavelength: str, seed: int):
    """Pose of the reference volume on the cell, from a start moved at random by `seed`."""
    part, cell = R.cell_target(R.design(data))
    fit = R.CellFit(part, cell)
    fit.levels = ((0.5, 15000, 2), (0.3, 40000, 2))
    rng = np.random.default_rng(seed)
    index = np.argwhere(ndimage.binary_dilation(cell, iterations=8))
    fit.points = [part.positions(index[rng.integers(len(index), size=n)]) for _, n, _ in fit.levels]
    fit.truth = [
        R.sample(R.blurred(part, sigma), p)
        for (sigma, _, _), p in zip(fit.levels, fit.points, strict=True)
    ]
    volume = load(data, data, wavelength, REFERENCE, (24, 24, 20))
    start = np.array(STARTS[wavelength]) + rng.normal(0, 0.3, 9) * R.UNIT
    return fit(volume, start, MIRROR[wavelength])[0].tolist()


def fit_poses(data: Path, wavelength: str) -> list:
    with ProcessPoolExecutor(3) as pool:
        return list(pool.map(fit_pose, [data] * 3, [wavelength] * 3, (1, 2, 3)))


def band(volume: R.Volume, sigma: float) -> R.Volume:
    wide = R.blurred(volume, 2.5 * sigma + 1).step
    return R.Volume(R.blurred(volume, sigma).step - wide, volume.size)


def tie(reference: R.Volume, volume: R.Volume, centre: np.ndarray):
    """Pose of `volume` on `reference` by the rods of the whole block, and its NCC."""
    origin = np.zeros(3, np.float32)
    rng = np.random.default_rng(0)
    points = rng.uniform(-1, 1, (3, 25000)) * np.array([[27], [27], [14]]) + centre[:, None]
    points = points.astype(np.float32)

    def loss(q, v, p, t):
        over = np.maximum(abs(q[6:] * R.UNIT[6:]) - R.SCALE_LIMIT, 0).sum()
        return 50 * over - R.ncc(t, R.sample(v, R.move(p, q * R.UNIT, (1, 1, 1), origin)))

    p = points[:, :4000]
    v, t = band(volume, 1.0), R.sample(band(reference, 1.0), p)
    shifts = product((-1, 0, 1), (-1, 0, 1), np.arange(-8, 8.1, 0.5))
    pose = min((np.r_[s, np.zeros(6)] / R.UNIT for s in shifts), key=lambda q: loss(q, v, p, t))
    for sigma, count in ((1.0, 6000), (0.5, 12000), (0.3, 25000)):
        p = points[:, :count]
        v, t = band(volume, sigma), R.sample(band(reference, sigma), p)
        options = {"maxiter": 2, "xtol": 5e-3, "ftol": 1e-5, "direc": np.eye(9) * 0.3}
        r = minimize(loss, pose, args=(v, p, t), method="Powell", options=options)
        pose = r.x
    return pose * R.UNIT, -float(r.fun)


def measures(step: np.ndarray, truth: Truth) -> list[float]:
    cell, nucleus = truth.cell, truth.nucleus
    body = cell & ~nucleus & ~truth.lines
    return [
        float(np.sqrt(((step - truth.step) ** 2).mean())),
        float(step[body].mean() - step[nucleus].mean()),
        R.ncc(step, truth.step),
        R.ncc(step[cell], truth.step[cell]),
    ]


def wrong_places(step: np.ndarray, truth: Truth) -> list[float]:
    """Contrast with the nucleus and lines in place, then turned and mirrored within the cell."""
    inside = truth.points[:, truth.cell]
    step = step[truth.cell]
    part = (truth.nucleus | truth.lines)[truth.cell]
    middle = inside.mean(1)[:, None]
    tree = cKDTree(inside[:, part].T)
    near = 1.2 * np.median(tree.query(inside[:, part].T[:2000], k=2)[0][:, 1])
    found = [float(step[~part].mean() - step[part].mean())]
    for side, angle in product((1, -1), range(0, 360, 30)):
        if (side, angle) == (1, 0):
            continue
        turn = Rotation.from_euler("z", angle, degrees=True).as_matrix() @ np.diag([side, 1, 1])
        back = (turn.T @ (inside - middle) + middle).T
        there = tree.query(back, distance_upper_bound=near)[0] < near
        if there.sum() > 0.6 * part.sum():
            found.append(float(step[~there].mean() - step[there].mean()))
    return found


def score(data: Path, out: Path, wavelength: str, name: str, truth: Truth, poses: list) -> dict:
    volume = load(data, out, wavelength, name)
    placed, quality = np.zeros(9), 1.0
    if name != REFERENCE:
        reference = load(data, out, wavelength, REFERENCE)
        placed, quality = tie(reference, volume, np.array(poses[0][:3]))
    rows, changed, wrong = [], [], []
    for pose in poses:
        points = R.move(truth.points, pose, MIRROR[wavelength], truth.centre)
        step = R.sample(volume, R.move(points, placed, (1, 1, 1), np.zeros(3, np.float32)))
        rows.append(measures(step, truth))
        changed.append(
            {k: float(np.sqrt(((step - v) ** 2).mean())) for k, v in truth.changed.items()}
        )
        wrong = wrong or wrong_places(step, truth)
    return {
        "tie": quality,
        "tie pose": placed.tolist(),
        "poses": rows,
        "changed": changed,
        "wrong places": wrong,
    }


def report(wavelength: str, results: dict, blank: list[float]) -> None:
    print(f"\n{wavelength} nm, mean over the poses (largest minus smallest)")
    print(f"{'':12}" + "".join(f"{m:>20}" for m in MEASURES) + f"{'tie':>8}")
    for name, r in results.items():
        columns = zip(*r["poses"], strict=True)
        cells = [f"{np.mean(c):.5f} ({np.ptp(c):.5f})" for c in columns]
        print(f"{name:12}" + "".join(f"{c:>20}" for c in cells) + f"{r['tie']:8.3f}")
    print(f"{'blank cell':12}" + "".join(f"{b:>11.5f}{'':9}" for b in blank))
    mean = {n: np.mean(results[n]["poses"], 0) for n in R.METHODS}
    best = [min(R.METHODS, key=lambda n: mean[n][0])]
    best += [max(R.METHODS, key=lambda n, k=k: mean[n][k]) for k in (1, 2)]
    for name in [n for n in results if n not in R.METHODS]:
        print(f"\n{name} minus the best published volume, pose by pose")
        ahead = []
        for k, rival in enumerate(best):
            pairs = zip(results[name]["poses"], results[rival]["poses"], strict=True)
            gap = [a[k] - b[k] for a, b in pairs]
            ahead.append(all(g < 0 if k == 0 else g > 0 for g in gap))
            print(f"  {MEASURES[k]:10} {rival:8}" + "".join(f"{g:+10.5f}" for g in gap))
        pairs = zip(results[name]["changed"], results[best[0]]["changed"], strict=True)
        margin = max(a[k] - b[k] for a, b in pairs for k in a)
        print(f"  S1 for the changed designs, least favourable: {margin:+.5f}")
        print("  ahead on all three in every pose:", "yes" if all(ahead) and margin < 0 else "no")
    print("\nnucleus contrast with the mask in place, and over the mean of the wrong places")
    for name, r in results.items():
        true, *wrong = r["wrong places"]
        print(
            f"  {name:12}{true:+.5f} {true - np.mean(wrong):+.5f}"
            f"  highest of the {len(wrong)} wrong places {max(wrong):+.5f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("wavelength", choices=R.WAVELENGTHS)
    parser.add_argument("--fit-poses", action="store_true", help="fit the poses again")
    parser.add_argument("--jobs", type=int, default=2, help="volumes scored at once, 2 GB each")
    a = parser.parse_args()
    poses = json.loads(POSES.read_text("utf-8"))[a.wavelength]
    if a.fit_poses:
        fitted = fit_poses(a.data, a.wavelength)
        shift = np.abs(np.array(fitted) - poses).max(0)
        print("fitted again; largest change of any pose:", np.round(shift, 4).tolist())
        poses = fitted
    truth = read_truth(a.data)
    blank = np.where(truth.cell, truth.step[truth.cell].mean(), 0).astype(np.float32)
    own = sorted(p.stem.split("_", 1)[1] for p in a.out.glob(f"{a.wavelength}_*.npy"))
    names = [*R.METHODS, *own]
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = [pool.submit(score, a.data, a.out, a.wavelength, n, truth, poses) for n in names]
        results = {n: j.result() for n, j in zip(names, jobs, strict=True)}
    # Inside the cell the blank volume is constant and its NCC is not defined; it is shown as 0.
    report(a.wavelength, results, [*measures(blank, truth)[:3], 0.0])
    (a.out / f"{a.wavelength}_scores.json").write_text(json.dumps(results, indent=1), "utf-8")


if __name__ == "__main__":
    main()
