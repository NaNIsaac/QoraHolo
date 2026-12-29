"""Multi-slice reconstruction of one organoid phantom, settings chosen on held-out views.

    python benchmarks/organoid/multi_slice.py <output folder> MLO

Starts from the first-order setting that first_order.py found best, run again without the held-out
views. The candidates are the ones listed in docs/benchmarks/organoid-protocol.md. The design is
not read. Stops after the first setting if all of them would take more than two hours.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from fields import N_OIL, geometry
from first_order import DEPTH, residual, rytov, views

import qoraholo as qh

WEIGHTS = (0.0, 0.01, 0.03, 0.1, 0.3)
SHORT, LONG = 10, 30
LONGEST = 7200


def main(folder: Path, phantom: str) -> None:
    ratio, illumination, lit, held = views(folder, phantom)
    fields = rytov(ratio)
    check = (ratio[held], illumination[held], lit[held])
    listed = json.loads((folder / f"{phantom}_first_order.json").read_text("utf-8"))
    options, first, _ = min(listed, key=lambda r: r[1])
    print(phantom, "start", options, f"residual {first:.4f}", flush=True)

    def solve(use, weight, iterations):
        initial = qh.reconstruct(
            fields[use], illumination[use], geometry(), nz=DEPTH, backend="cuda", **options
        )
        start = time.perf_counter()
        volume, loss = qh.bpm_reconstruct(
            ratio[use],
            illumination[use],
            geometry(),
            initial,
            iterations=iterations,
            tv_weight=weight,
            backend="cuda",
            return_loss=True,
        )
        return volume, loss, time.perf_counter() - start

    rows = []

    def trial(weight, iterations):
        volume, loss, seconds = solve(~held, weight, iterations)
        rows.append((weight, iterations, residual(volume, *check), seconds, loss.tolist()))
        print(
            f"weight {weight} iterations {iterations} residual {rows[-1][2]:.4f} "
            f"loss {loss[0]:.4g} to {loss[-1]:.4g} {seconds:.1f} s",
            flush=True,
        )
        return seconds

    total = len(WEIGHTS) * SHORT + 3 * LONG
    for weight in WEIGHTS:
        seconds = trial(weight, SHORT)
        if len(rows) == 1:
            print(f"all settings: about {seconds / SHORT * total / 60:.0f} min", flush=True)
            if seconds / SHORT * total > LONGEST:
                raise SystemExit("more than two hours, stopped after the first setting")
    for weight, *_ in sorted(rows, key=lambda r: r[2])[:2]:
        trial(weight, LONG)
    weight, iterations, *_ = best = min(rows, key=lambda r: r[2])
    volume, _, seconds = solve(np.ones(len(ratio), bool), weight, iterations)
    np.save(folder / f"{phantom}_multislice.npy", volume - N_OIL)
    print("kept", best[:4], f"all views {seconds:.1f} s", flush=True)
    with np.load(folder / f"{phantom}_fields.npz") as file:
        cut = file["cut"]
    if cut.any():
        volume, _, seconds = solve(~cut, weight, iterations)
        np.save(folder / f"{phantom}_multislice_uncut.npy", volume - N_OIL)
        print(f"the same without {cut.sum()} views that are cut off: {seconds:.1f} s", flush=True)
    (folder / f"{phantom}_multislice.json").write_text(json.dumps(rows, indent=1), "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
