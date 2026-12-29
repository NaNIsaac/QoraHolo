"""Multi-slice reconstruction of the measured phantom, settings chosen on held-out projections.

    python multi_slice.py <data folder> <output folder> 633

Starts from the first-order setting that first_order.py found best, run again without the held-out
projections. The candidates are the ones listed in docs/benchmarks/phantom-protocol.md. The design
is not read.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from first_order import DEPTH, HOLD_OUT, projections, residual

import qoraholo as qh

WEIGHTS = (0.0, 0.01, 0.03, 0.1, 0.3)
SHORT, LONG = 10, 30


def main(data: Path, out: Path, wavelength: str) -> None:
    amplitude, phase, illumination, geometry = projections(data, wavelength)
    ratio = (amplitude * np.exp(1j * phase)).astype(np.complex64)
    measured = ~(phase == 0).all(0)
    held = np.zeros(len(ratio), bool)
    held[HOLD_OUT // 2 :: HOLD_OUT] = True
    nz = round(DEPTH / geometry.pixel / 2) * 2

    listed = json.loads((out / f"{wavelength}_rytov.json").read_text("utf-8"))
    name, options, first, _ = min((r for r in listed if r[1]), key=lambda r: r[2])
    stored = (np.log(amplitude) + 1j * phase).astype(np.complex64)
    fields = stored if name == "stored" else qh.rytov(ratio, "cuda")

    def start(use):
        return qh.reconstruct(
            fields[use], illumination[use], geometry, nz=nz, backend="cuda", **options
        )

    def solve(use, initial, weight, iterations):
        begin = time.perf_counter()
        volume, loss = qh.bpm_reconstruct(
            ratio[use],
            illumination[use],
            geometry,
            initial,
            iterations=iterations,
            tv_weight=weight,
            backend="cuda",
            return_loss=True,
        )
        return volume, loss, time.perf_counter() - begin

    print(wavelength, "nz", nz, "start", name, options, f"residual {first:.4f}", flush=True)
    initial = start(~held)
    rows = []

    def trial(weight, iterations):
        volume, loss, seconds = solve(~held, initial, weight, iterations)
        error = residual(volume, ratio[held], illumination[held], geometry, measured)
        rows.append((weight, iterations, error, seconds, loss.tolist()))
        print(
            f"weight {weight} iterations {iterations} residual {error:.4f} "
            f"loss {loss[0]:.4g} to {loss[-1]:.4g} {seconds:.1f} s",
            flush=True,
        )

    for weight in WEIGHTS:
        trial(weight, SHORT)
    for weight, *_ in sorted(rows, key=lambda r: r[2])[:2]:
        trial(weight, LONG)
    weight, iterations, *_ = best = min(rows, key=lambda r: r[2])
    volume, loss, seconds = solve(np.ones(len(ratio), bool), start(slice(None)), weight, iterations)
    np.save(out / f"{wavelength}_multislice.npy", volume - geometry.n_medium)
    print("kept", best[:4], f"all projections {seconds:.1f} s", flush=True)
    (out / f"{wavelength}_multislice.json").write_text(json.dumps(rows, indent=1), "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
