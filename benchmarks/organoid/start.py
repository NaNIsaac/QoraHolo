"""The multi-slice run again from other starting volumes, chosen on held-out views.

    python benchmarks/organoid/start.py <output folder> MLO

Everything but the start is the setting that multi_slice.py kept. The starts are the ones listed in
docs/benchmarks/organoid-protocol.md. The design is not read. If a new start has a lower held-out
error than the first one, the volume from all views is written as `<phantom>_start.npy`.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from fields import N_OIL, PIXEL, geometry
from first_order import DEPTH, residual, rytov, views
from scipy import ndimage

import qoraholo as qh

STARTS = {
    "oil": lambda step: np.zeros_like(step),
    "half": lambda step: step / 2,
    "blurred by 1 µm": lambda step: ndimage.gaussian_filter(step, 1 / PIXEL),
    "blurred by 3 µm": lambda step: ndimage.gaussian_filter(step, 3 / PIXEL),
}


def main(folder: Path, phantom: str) -> None:
    ratio, illumination, lit, held = views(folder, phantom)
    fields = rytov(ratio)
    check = (ratio[held], illumination[held], lit[held])
    listed = json.loads((folder / f"{phantom}_first_order.json").read_text("utf-8"))
    options = min(listed, key=lambda r: r[1])[0]
    tried = json.loads((folder / f"{phantom}_multislice.json").read_text("utf-8"))
    weight, iterations, before, *_ = min(tried, key=lambda r: r[2])
    print(phantom, f"weight {weight} iterations {iterations}, first start {before:.4f}", flush=True)

    def solve(use, change):
        first = qh.reconstruct(
            fields[use], illumination[use], geometry(), nz=DEPTH, backend="cuda", **options
        )
        initial = (N_OIL + change(first - N_OIL)).astype(np.float32)
        begin = time.perf_counter()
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
        return volume, loss, time.perf_counter() - begin

    rows = []
    for name, change in STARTS.items():
        volume, loss, seconds = solve(~held, change)
        rows.append((name, residual(volume, *check), seconds, loss.tolist()))
        print(
            f"{name}: residual {rows[-1][1]:.4f} loss {loss[0]:.4g} to {loss[-1]:.4g} "
            f"{seconds:.1f} s",
            flush=True,
        )
    (folder / f"{phantom}_start.json").write_text(json.dumps(rows, indent=1), "utf-8")
    name, error, *_ = min(rows, key=lambda r: r[1])
    if error >= before:
        print("no start is better than the first one; no new volume", flush=True)
        return
    volume, _, seconds = solve(np.ones(len(ratio), bool), STARTS[name])
    np.save(folder / f"{phantom}_start.npy", volume - N_OIL)
    print(f"kept {name}, residual {error:.4f}, all views {seconds:.1f} s", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
