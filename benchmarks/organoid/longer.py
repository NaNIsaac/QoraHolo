"""The multi-slice run with more iterations, chosen on held-out views.

    python benchmarks/organoid/longer.py <output folder> MLO

Everything but the iterations is the setting that start.py kept. The numbers of iterations are the
ones listed in docs/benchmarks/organoid-protocol.md. The design is not read. If more iterations
lower the held-out error, the volume from all views is written as `<phantom>_longer.npy`.

Held-out runs already in `<phantom>_longer.json` are read from it, so a stopped run goes on where it
was. Delete that file after changing any step before this one.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from fields import N_OIL, geometry
from first_order import DEPTH, residual, rytov, views
from start import STARTS

import qoraholo as qh

ITERATIONS = (100, 300)


def main(folder: Path, phantom: str) -> None:
    ratio, illumination, lit, held = views(folder, phantom)
    fields = rytov(ratio)
    check = (ratio[held], illumination[held], lit[held])
    listed = json.loads((folder / f"{phantom}_first_order.json").read_text("utf-8"))
    options = min(listed, key=lambda r: r[1])[0]
    tried = json.loads((folder / f"{phantom}_multislice.json").read_text("utf-8"))
    weight = min(tried, key=lambda r: r[2])[0]
    started = json.loads((folder / f"{phantom}_start.json").read_text("utf-8"))
    name, before, *_ = min(started, key=lambda r: r[1])
    print(phantom, f"weight {weight} start {name}, 30 iterations {before:.4f}", flush=True)

    def solve(use, iterations):
        first = qh.reconstruct(
            fields[use], illumination[use], geometry(), nz=DEPTH, backend="cuda", **options
        )
        begin = time.perf_counter()
        volume, loss = qh.bpm_reconstruct(
            ratio[use],
            illumination[use],
            geometry(),
            (N_OIL + STARTS[name](first - N_OIL)).astype(np.float32),
            iterations=iterations,
            tv_weight=weight,
            backend="cuda",
            return_loss=True,
        )
        return volume, loss, time.perf_counter() - begin

    saved = folder / f"{phantom}_longer.json"
    rows = json.loads(saved.read_text("utf-8")) if saved.exists() else []
    done = {r[0] for r in rows}
    for iterations in (n for n in ITERATIONS if n not in done):
        volume, loss, seconds = solve(~held, iterations)
        rows.append((iterations, residual(volume, *check), seconds, loss.tolist()))
        saved.write_text(json.dumps(rows, indent=1), "utf-8")
        print(
            f"{iterations} iterations: residual {rows[-1][1]:.4f} {seconds:.0f} s, loss at every "
            f"30th {[float(f'{v:.3g}') for v in loss[::30]]}",
            flush=True,
        )
    iterations, error, *_ = min(rows, key=lambda r: r[1])
    if error >= before:
        print("more iterations do not lower the error; no new volume", flush=True)
        return
    volume, _, seconds = solve(np.ones(len(ratio), bool), iterations)
    np.save(folder / f"{phantom}_longer.npy", volume - N_OIL)
    print(f"kept {iterations}, residual {error:.4f}, all views {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
