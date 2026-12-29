"""Scores on the design of the two high-contrast organoid phantoms.

    python benchmarks/organoid/score.py <reconstructions .mat> <output .json> [--own <folder>]

Scores the published volumes and, with --own, every `<phantom>_*.npy` that first_order.py and
multi_slice.py left there: the index step, order (z, y, x), voxels of 0.3025 µm.

Needs numpy, scipy and h5py. The rules are in docs/benchmarks/organoid-protocol.md.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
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
OWN = np.full(3, 2048 / 512 * 5.5 / 72.73)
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


def sample(volume: np.ndarray, points: np.ndarray, voxel: np.ndarray = VOXEL) -> np.ndarray:
    index = points / voxel[:, None] + (np.array(volume.shape)[:, None] - 1) / 2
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


def tie(reference: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Our volume, flipped or mirrored if need be, its pose on the published one, and the NCC.

    The published volume decides alone where the two are compared; the design is not read. Every
    turn about the optical axis in steps of 10 degrees, with and without a flip along the axis and
    a mirror, is tried on a coarse grid; the five best that differ are fitted.
    """
    smooth = blurred(reference, 2.0)
    label, _ = ndimage.label(smooth > 0.25 * np.percentile(smooth, 99.9))
    body = label == 1 + np.argmax(np.bincount(label.ravel())[1:])
    index = np.argwhere(ndimage.distance_transform_edt(~body, sampling=VOXEL) <= 6)
    centre = positions(np.argwhere(body), body.shape).mean(1)
    rng = np.random.default_rng(0)
    limit = np.r_[60, 60, 60, 360, LIMIT[4:]]

    def loss(q, v, p, t):
        over = np.maximum(abs(q * UNIT / limit) - 1, 0).sum()
        return 5 * over - ncc(t, sample(v, move(p, q * UNIT, centre), OWN))

    def refine(way, pose, sigma, count, rounds):
        p = positions(index[rng.integers(len(index), size=count)], body.shape)
        extra = (soft[way, sigma], p, sample(blurred(reference, sigma), p))
        options = {"maxiter": rounds, "xtol": 3e-3, "ftol": 1e-6, "direc": np.eye(9) * 0.5}
        return minimize(loss, pose, args=extra, method="Powell", options=options)

    ways = {w: own[:: -1 if w[0] else 1, :, :: -1 if w[1] else 1] for w in product((0, 1), (0, 1))}
    filtered = {g: ndimage.gaussian_filter(own, g / OWN) for g in (2.0, 1.0, 0.5)}
    soft = {
        ((flip, mirror), g): np.ascontiguousarray(v[:: 1 - 2 * flip, :, :: 1 - 2 * mirror])
        for g, v in filtered.items()
        for flip, mirror in ways
    }
    pitch = 2.0
    grid = [np.arange(-n / 2, n / 2, pitch) for n in body.shape * VOXEL]
    shape = tuple(len(g) for g in grid)
    mesh = np.stack(np.meshgrid(*grid, indexing="ij")).reshape(3, -1)
    fixed = sample(smooth, mesh).reshape(shape)
    fixed = np.conj(np.fft.rfftn(fixed - fixed.mean()))
    found = []
    for way, angle in product(ways, range(0, 360, 10)):
        pose = np.r_[np.zeros(3), angle, np.zeros(5)]
        moving = sample(soft[way, 2.0], move(mesh, pose, centre), OWN).reshape(shape)
        spread = np.linalg.norm(moving - moving.mean())
        overlap = np.fft.irfftn(np.fft.rfftn(moving - moving.mean()) * fixed, shape) / spread
        shift = np.array(np.unravel_index(overlap.argmax(), shape))
        shift = np.where(shift > np.array(shape) / 2, shift - shape, shift) * pitch
        pose[:3] = Rotation.from_euler("x", angle, degrees=True).as_matrix() @ shift
        found.append((overlap.max(), way, pose))
    best = []
    for _, way, pose in sorted(found, key=lambda f: -f[0]):
        apart = [w != way or abs((q[3] - pose[3] + 180) % 360 - 180) > 20 for w, q in best]
        if all(apart):
            best.append((way, pose))
        if len(best) == 5:
            break
    tried = [(w, refine(w, q / UNIT, 2.0, 8000, 3)) for w, q in best]
    tried = [(w, refine(w, r.x, 1.0, 15000, 3)) for w, r in tried]
    tried.sort(key=lambda t: t[1].fun)
    for (flip, mirror), r in tried:
        print(f"    flip {flip} mirror {mirror} turn {r.x[3]:7.1f} NCC {-r.fun:.3f}")
    way, r = tried[0]
    r = refine(way, r.x, 1.0, 25000, 6)
    r = refine(way, r.x, 0.5, 60000, 6)
    return np.ascontiguousarray(ways[way]), r.x * UNIT, centre, -float(r.fun)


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


def score(path: Path, phantom: str, system: str | Path, poses: list) -> dict:
    design = read(path, phantom, "Design")
    truth = read_truth(design)
    placed, quality, voxel = np.zeros(9), None, VOXEL
    if isinstance(system, Path):
        reference = read(path, phantom, REFERENCE)
        own = np.load(system).astype(np.float32)
        volume, placed, centre, quality = tie(reference, own)
        print(f"  {system.stem}: tie {np.round(placed, 2).tolist()}, NCC {quality:.4f}", flush=True)
        voxel = OWN
    else:
        volume = read(path, phantom, system)
    if system in OTHERS:
        pose, quality = fit(volume, design, outline_of(design), np.zeros(9), 0)
        poses = [pose]
    rows, changed = [], []
    for pose in poses:
        points = move(truth.points, np.array(pose), truth.centre)
        if isinstance(system, Path):
            points = move(points, placed, centre)
        step = sample(volume, points, voxel)
        rows.append(measures(step, truth))
        changed.append(
            {k: float(np.sqrt(((step - v) ** 2).mean())) for k, v in truth.changed.items()}
        )
    blank = np.where(truth.outline, truth.step[truth.outline].mean(), 0).astype(np.float32)
    counts = [int(m.sum()) for m in (truth.outline, truth.material, truth.lumen)]
    return {
        "own fit": [np.asarray(placed if isinstance(system, Path) else poses[0]).tolist(), quality],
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
    for name in [n for n in results if n not in (REFERENCE, *OTHERS)]:
        own = results[name]
        print(f"\n  {name} minus {REFERENCE}, pose by pose; NCC of the tie {own['own fit'][1]:.4f}")
        ahead = []
        for k, sign in ((0, -1), (1, 1), (2, 1)):
            gaps = [a[k] - b[k] for a, b in zip(own["poses"], first["poses"], strict=True)]
            ahead.append(all(sign * g > 0 for g in gaps))
            print(f"    {MEASURES[k]:9}" + "".join(f"{g:+10.5f}" for g in gaps))
        pairs = zip(own["changed"], first["changed"], strict=True)
        margin = max(a[k] - b[k] for a, b in pairs for k in a)
        print(f"    S1 for the changed designs, least favourable: {margin:+.5f}")
        print("    ahead by the rule:", "yes" if all(ahead) and margin < 0 else "no")
    changed = {k: [c[k] for c in first["changed"]] for k in first["changed"][0]}
    print(f"  S1 of {REFERENCE} for the changed designs, mean over the poses")
    print("  " + ", ".join(f"{k} {np.mean(v):.5f}" for k, v in changed.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("volumes", type=Path, help="3D refractive index reconstructions.mat")
    parser.add_argument("out", type=Path, help="JSON file for the scores")
    parser.add_argument("--own", type=Path, help="folder with <phantom>_*.npy volumes of ours")
    parser.add_argument("--jobs", type=int, default=3, help="processes, about 2 GB each")
    a = parser.parse_args()
    saved = {}
    systems = {p: [REFERENCE, *OTHERS] for p in PHANTOMS}
    if a.own:
        for p in PHANTOMS:
            systems[p] += sorted(a.own.glob(f"{p}_*.npy"))
    with ProcessPoolExecutor(a.jobs) as pool:
        fits = {
            p: [pool.submit(fit_reference, a.volumes, p, s) for s in (1, 2, 3)] for p in PHANTOMS
        }
        fits = {p: [f.result() for f in jobs] for p, jobs in fits.items()}
        jobs = {
            (p, s): pool.submit(score, a.volumes, p, s, [pose.tolist() for pose, _ in fits[p]])
            for p in PHANTOMS
            for s in systems[p]
        }
        for p in PHANTOMS:
            results = {
                s.stem.split("_", 1)[1] if isinstance(s, Path) else s: jobs[p, s].result()
                for s in systems[p]
            }
            report(p, fits[p], results)
            saved[p] = {"fits": [[q.tolist(), n] for q, n in fits[p]], "scores": results}
    a.out.write_text(json.dumps(saved, indent=1), "utf-8")


if __name__ == "__main__":
    main()
