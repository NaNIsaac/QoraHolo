"""First-order reconstruction of the measured phantom, settings chosen on held-out projections.

    python first_order.py <data folder> <output folder> 633

The candidates are the ones listed in docs/benchmarks/phantom-protocol.md. The design is not read.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import qoraholo as qh

HOLD_OUT = 10
DEPTH = 56.0
AMPLITUDE_FLOOR = 0.05
SOLVERS = [{"iterations": 0}]
SOLVERS += [{"solver": "gp", "iterations": n} for n in (5, 10, 20, 40)]
SOLVERS += [{"solver": "tv", "iterations": 20, "tv_weight": w} for w in (3e-3, 1e-2, 3e-2, 1e-1)]


def projections(folder: Path, wavelength: str):
    """Field ratios (count, n, n), their stored phase, illumination frequencies and geometry."""
    m = loadmat(folder / f"{wavelength}nm_Sinogram.mat")
    value = {k: float(m[k][0, 0]) for k in ("lambda", "n_immersion", "NA", "dx")}
    phase = m["SINOph"].transpose(2, 0, 1)
    amplitude = np.maximum(m["SINOamp"].transpose(2, 0, 1), AMPLITUDE_FLOOR)
    geometry = qh.Geometry(value["lambda"], value["n_immersion"], value["NA"], value["dx"])
    illumination = m["rayXY"].T * value["n_immersion"] / value["lambda"]
    return amplitude, phase, illumination.astype(np.float32), geometry


def residual(volume, ratio, illumination, geometry, measured) -> float:
    """Relative field error of the projections computed from the volume, inside the aperture."""
    error = signal = 0.0
    for k in range(0, len(ratio), 3):
        model = qh.bpm_forward(volume, illumination[k : k + 3], geometry, backend="cuda")
        error += float((np.abs(model - ratio[k : k + 3]) ** 2)[:, measured].sum())
        signal += float((np.abs(ratio[k : k + 3] - 1) ** 2)[:, measured].sum())
    return (error / signal) ** 0.5


def main(data: Path, out: Path, wavelength: str) -> None:
    amplitude, phase, illumination, geometry = projections(data, wavelength)
    ratio = (amplitude * np.exp(1j * phase)).astype(np.complex64)
    measured = ~(phase == 0).all(0)
    held = np.zeros(len(ratio), bool)
    held[HOLD_OUT // 2 :: HOLD_OUT] = True
    nz = round(DEPTH / geometry.pixel / 2) * 2
    rytov = {
        "stored": (np.log(amplitude) + 1j * phase).astype(np.complex64),
        "unwrapped here": qh.rytov(ratio, "cuda"),
    }
    empty = np.full((nz, *ratio.shape[1:]), geometry.n_medium, np.float32)
    rows = [("empty", {}, residual(empty, ratio[held], illumination[held], geometry, measured), 0)]
    print(wavelength, "nz", nz, "held out", held.sum(), "empty volume residual", rows[0][2])
    for name, fields in rytov.items():
        for options in SOLVERS:
            start = time.perf_counter()
            volume = qh.reconstruct(
                fields[~held], illumination[~held], geometry, nz=nz, backend="cuda", **options
            )
            seconds = time.perf_counter() - start
            error = residual(volume, ratio[held], illumination[held], geometry, measured)
            rows.append((name, options, error, seconds))
            print(f"{name:15} {options} residual {error:.4f} {seconds:.1f} s", flush=True)
    for solver in ("gp", "tv"):
        best = min((r for r in rows if r[1].get("solver") == solver), key=lambda r: r[2])
        start = time.perf_counter()
        volume = qh.reconstruct(
            rytov[best[0]], illumination, geometry, nz, backend="cuda", **best[1]
        )
        seconds = time.perf_counter() - start
        np.save(out / f"{wavelength}_rytov_{solver}.npy", volume - geometry.n_medium)
        print("kept", solver, best, f"all projections {seconds:.1f} s", flush=True)
    (out / f"{wavelength}_rytov.json").write_text(json.dumps(rows, indent=1), "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
