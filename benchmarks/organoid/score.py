"""Scores of the published volumes on the design of the two high-contrast organoid phantoms.

    python benchmarks/organoid/score.py <reconstructions .mat> <output .json> [--jobs N]

Needs numpy, scipy and h5py. The rules are in docs/benchmarks/organoid-protocol.md.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

PHANTOMS = ("MLO", "MTLO")
REFERENCE = "NIR-HT"
OTHERS = ("VIS-HT", "IDT")
VOXEL = np.array([1.0, 0.25, 0.25])
MARGIN = 1.0
INDEX_ERROR = 0.0014
SURFACE_ERROR = 0.25
DENSE, LOW, ANY = 0.03, 0.0125, 0.005
CLOSING = 4.0
LIMIT = np.array([15, 15, 15, 10, 10, 10, 0.25, 0.12, 0.12])
UNIT = np.array([1, 1, 1, 1, 1, 1, 0.01, 0.01, 0.01])
MEASURES = ("S1", "contrast", "NCC", "NCC inside", "mass")


@dataclass
class Truth:
    """The design at the points of its filled outline and of the margin around it."""

    points: np.ndarray
    centre: np.ndarray
    step: np.ndarray
    outline: np.ndarray
    material: np.ndarray
    lumen: np.ndarray
    changed: dict[str, np.ndarray]


def read(path: Path, phantom: str, system: str) -> np.ndarray:
    def text(ref) -> str:
        return "".join(map(chr, file[ref][()].ravel()))

    with h5py.File(path) as file:
        r = file["results"]
        for i in range(r["REC"].shape[0]):
            labels = [text(r[k][i, 0]) for k in ("organoid_id", "contrast", "system")]
            if labels[0] == phantom and "high" in labels[1].lower() and labels[2] == system:
                return np.nan_to_num(file[r["REC"][i, 0]][()].astype(np.float32))
    raise LookupError(f"no high-contrast volume of {phantom} by {system}")


def positions(index: np.ndarray, shape: tuple) -> np.ndarray:
    return (index.T - (np.array(shape)[:, None] - 1) / 2).astype(np.float32) * VOXEL[:, None]


def sample(volume: np.ndarray, points: np.ndarray) -> np.ndarray:
    index = points / VOXEL[:, None] + (np.array(volume.shape)[:, None] - 1) / 2
    return ndimage.map_coordinates(volume, index, order=1, output=np.float32)


def blurred(volume: np.ndarray, sigma: float) -> np.ndarray:
    return ndimage.gaussian_filter(volume, sigma / VOXEL)


def move(points: np.ndarray, pose: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Points of the design in the volume: shifts (µm), rotations (degrees), scales minus one."""
    turn = Rotation.from_euler("xyz", pose[3:6], degrees=True).as_matrix()
    scaled = (points - centre[:, None]) * (1 + np.asarray(pose[6:])[:, None])
    return turn @ scaled + centre[:, None] + np.asarray(pose[:3])[:, None]


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(dtype=np.float64), b - b.mean(dtype=np.float64)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def outline_of(design: np.ndarray) -> np.ndarray:
    """The printed shape with its lumens, those open to the outside by a gap included."""
    width = np.ceil(2 * CLOSING / VOXEL).astype(int)
    printed = np.pad(design > ANY, [(w, w) for w in width])
    grown = ndimage.distance_transform_edt(~printed, sampling=VOXEL) <= CLOSING
    grown = ndimage.binary_fill_holes(grown)
    closed = ndimage.distance_transform_edt(grown, sampling=VOXEL) > CLOSING
    return (closed | printed)[tuple(slice(w, -w) for w in width)]


def core(mask: np.ndarray) -> np.ndarray:
    return ndimage.distance_transform_edt(mask, sampling=VOXEL) >= MARGIN


def read_truth(design: np.ndarray) -> Truth:
    outline, material = outline_of(design), design > ANY
    region = ndimage.distance_transform_edt(~outline, sampling=VOXEL) <= MARGIN
    slope = np.sqrt(sum((g / v) ** 2 for g, v in zip(np.gradient(design), VOXEL, strict=True)))
    changed = {
        "index up": design + INDEX_ERROR * material,
        "index down": design - INDEX_ERROR * material,
        "thicker": design + SURFACE_ERROR * slope,
        "thinner": design - SURFACE_ERROR * slope,
    }
    for axis, name in enumerate("zyx"):
        for sign in (1, -1):
            shift = np.zeros(3)
            shift[axis] = sign * SURFACE_ERROR / VOXEL[axis]
            changed[f"{'+' if sign > 0 else '-'}{name}"] = ndimage.shift(design, shift, order=1)
    return Truth(
        positions(np.argwhere(region), design.shape),
        positions(np.argwhere(outline), design.shape).mean(1),
        design[region],
        outline[region],
        core(design > DENSE)[region],
        core(outline & (design < LOW))[region],
        {k: v[region] for k, v in changed.items()},
    )


def fit(volume: np.ndarray, target: np.ndarray, outline: np.ndarray, start: np.ndarray, seed: int):
    """Pose of `volume` on `target` by the highest NCC around the outline, and that NCC."""
    rng = np.random.default_rng(seed)
    near = ndimage.distance_transform_edt(~outline, sampling=VOXEL) <= 4
    index = np.argwhere(near)
    centre = positions(np.argwhere(outline), outline.shape).mean(1)

    def loss(q, v, p, t):
        over = np.maximum(abs(q * UNIT / LIMIT) - 1, 0).sum()
        return 5 * over - ncc(t, sample(v, move(p, q * UNIT, centre)))

    pose = start / UNIT
    for sigma, count in ((3.0, 8000), (1.0, 25000), (0.5, 60000)):
        p = positions(index[rng.integers(len(index), size=count)], outline.shape)
        v, t = blurred(volume, sigma), sample(blurred(target, sigma), p)
        options = {"maxiter": 6, "xtol": 3e-3, "ftol": 1e-6, "direc": np.eye(9) * 0.5}
        r = minimize(loss, pose, args=(v, p, t), method="Powell", options=options)
        pose = r.x
    return pose * UNIT, -float(r.fun)


def fit_reference(path: Path, phantom: str, seed: int):
    design = read(path, phantom, "Design")
    spread = np.array([3, 3, 3, 3, 3, 3, 0.02, 0.02, 0.02])
    start = np.random.default_rng(seed).uniform(-1, 1, 9) * spread
    return fit(read(path, phantom, REFERENCE), design, outline_of(design), start, seed)


def measures(step: np.ndarray, truth: Truth) -> list[float]:
    inside = truth.outline
    return [
        float(np.sqrt(((step - truth.step) ** 2).mean(dtype=np.float64))),
        float(step[truth.material].mean() - step[truth.lumen].mean()),
        ncc(step, truth.step),
        ncc(step[inside], truth.step[inside]) if np.ptp(step[inside]) else 0.0,
        float(step.sum(dtype=np.float64) / truth.step.sum(dtype=np.float64)),
    ]


def score(path: Path, phantom: str, system: str, poses: list) -> dict:
    design, volume = read(path, phantom, "Design"), read(path, phantom, system)
    truth = read_truth(design)
    quality = None
    if system != REFERENCE:
        pose, quality = fit(volume, design, outline_of(design), np.zeros(9), 0)
        poses = [pose]
    rows, changed = [], []
    for pose in poses:
        points = move(truth.points, np.array(pose), truth.centre)
        step = sample(volume, points)
        rows.append(measures(step, truth))
        changed.append(
            {k: float(np.sqrt(((step - v) ** 2).mean())) for k, v in truth.changed.items()}
        )
    blank = np.where(truth.outline, truth.step[truth.outline].mean(), 0).astype(np.float32)
    counts = [int(m.sum()) for m in (truth.outline, truth.material, truth.lumen)]
    return {
        "own fit": [np.asarray(poses[0]).tolist(), quality],
        "poses": rows,
        "changed": changed,
        "blank": measures(blank, truth),
        "voxels: outline, material core, lumen core": counts,
        "design contrast": measures(truth.step, truth)[1],
    }


def report(phantom: str, fits: list, results: dict) -> None:
    first = results[REFERENCE]
    print(f"\n{phantom}, high contrast: mean over three poses (largest minus smallest)")
    for pose, quality in fits:
        print(f"  pose {np.round(pose, 3).tolist()} NCC of the fit {quality:.4f}")
    names = "voxels: outline, material core, lumen core"
    print(f"  {names} {first[names]}")
    print(f"  contrast of the design {first['design contrast']:.5f}")
    print(f"{'':12}" + "".join(f"{m:>20}" for m in MEASURES))
    for name, r in results.items():
        cells = [f"{np.mean(c):.5f} ({np.ptp(c):.5f})" for c in zip(*r["poses"], strict=True)]
        print(f"{name:12}" + "".join(f"{c:>20}" for c in cells))
    print(f"{'blank shape':12}" + "".join(f"{b:>11.5f}{'':9}" for b in first["blank"]))
    for name in OTHERS:
        pose, quality = results[name]["own fit"]
        print(f"  {name}: one fit of its own {np.round(pose, 3).tolist()}, NCC {quality:.4f}")
    changed = {k: [c[k] for c in first["changed"]] for k in first["changed"][0]}
    print(f"  S1 of {REFERENCE} for the changed designs, mean over the poses")
    print("  " + ", ".join(f"{k} {np.mean(v):.5f}" for k, v in changed.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("volumes", type=Path, help="3D refractive index reconstructions.mat")
    parser.add_argument("out", type=Path, help="JSON file for the scores")
    parser.add_argument("--jobs", type=int, default=3, help="processes, about 2 GB each")
    a = parser.parse_args()
    saved = {}
    with ProcessPoolExecutor(a.jobs) as pool:
        fits = {
            p: [pool.submit(fit_reference, a.volumes, p, s) for s in (1, 2, 3)] for p in PHANTOMS
        }
        fits = {p: [f.result() for f in jobs] for p, jobs in fits.items()}
        jobs = {
            (p, s): pool.submit(score, a.volumes, p, s, [pose.tolist() for pose, _ in fits[p]])
            for p in PHANTOMS
            for s in (REFERENCE, *OTHERS)
        }
        for p in PHANTOMS:
            results = {s: jobs[p, s].result() for s in (REFERENCE, *OTHERS)}
            report(p, fits[p], results)
            saved[p] = {"fits": [[q.tolist(), n] for q, n in fits[p]], "scores": results}
    a.out.write_text(json.dumps(saved, indent=1), "utf-8")


if __name__ == "__main__":
    main()
