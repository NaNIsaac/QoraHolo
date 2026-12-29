"""First-order reconstruction of one organoid phantom, settings chosen on held-out views.

    python benchmarks/organoid/first_order.py <output folder> MLO

Reads `<phantom>_fields.npz` of fields.py. The candidates are the ones listed in
docs/benchmarks/organoid-protocol.md. The design is not read.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from fields import N_OIL, geometry

import qoraholo as qh

DEPTH = 400
HOLD_OUT = 10
FLOOR = 0.05
SOLVERS = [{"iterations": 0}]
SOLVERS += [{"solver": "gp", "iterations": n} for n in (5, 10, 20, 40)]
SOLVERS += [{"solver": "tv", "iterations": 20, "tv_weight": w} for w in (3e-3, 1e-2, 3e-2, 1e-1)]


def views(folder: Path, phantom: str):
    """Field ratios, illumination frequencies, lit pixels, and which views are held out."""
    with np.load(folder / f"{phantom}_fields.npz") as file:
        ratio, illumination, lit = (file[k] for k in ("ratio", "illumination", "lit"))
    held = np.zeros(len(ratio), bool)
    held[HOLD_OUT // 2 :: HOLD_OUT] = True
    return ratio, illumination.astype(np.float32), lit, held


def residual(volume, ratio, illumination, lit) -> float:
    """Relative field error of the views computed from the volume, over the lit pixels."""
    error = signal = 0.0
    for k in range(0, len(ratio), 3):
        part = slice(k, k + 3)
        model = qh.bpm_forward(volume, illumination[part], geometry(), backend="cuda")
        error += float((np.abs(model - ratio[part]) ** 2)[lit[part]].sum())
        signal += float((np.abs(ratio[part] - 1) ** 2)[lit[part]].sum())
    return (error / signal) ** 0.5


def rytov(ratio: np.ndarray) -> np.ndarray:
    amplitude = np.maximum(np.abs(ratio), FLOOR)
    return qh.rytov((amplitude * np.exp(1j * np.angle(ratio))).astype(np.complex64), "cuda")


def main(folder: Path, phantom: str) -> None:
    ratio, illumination, lit, held = views(folder, phantom)
    fields = rytov(ratio)
    check = (ratio[held], illumination[held], lit[held])
    empty = np.full((DEPTH, *ratio.shape[1:]), N_OIL, np.float32)
    print(
        phantom, "held out", held.sum(), f"empty volume {residual(empty, *check):.4f}", flush=True
    )
    rows = []
    for options in SOLVERS:
        start = time.perf_counter()
        volume = qh.reconstruct(
            fields[~held], illumination[~held], geometry(), nz=DEPTH, backend="cuda", **options
        )
        seconds = time.perf_counter() - start
        rows.append((options, residual(volume, *check), seconds))
        print(f"{options} residual {rows[-1][1]:.4f} {seconds:.1f} s", flush=True)
    (folder / f"{phantom}_first_order.json").write_text(json.dumps(rows, indent=1), "utf-8")
    for solver in ("gp", "tv"):
        options, error, _ = min(
            (r for r in rows if r[0].get("solver") == solver), key=lambda r: r[1]
        )
        start = time.perf_counter()
        volume = qh.reconstruct(
            fields, illumination, geometry(), nz=DEPTH, backend="cuda", **options
        )
        seconds = time.perf_counter() - start
        np.save(folder / f"{phantom}_rytov_{solver}.npy", volume - N_OIL)
        print("kept", options, f"residual {error:.4f}, all views {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
