"""Field ratios and illumination directions of one organoid phantom from its raw holograms.

    python benchmarks/organoid/fields.py <Measurement data.zip> <output folder> MLO
    python benchmarks/organoid/fields.py --simulate <output folder> MLO

Reads the 180 pairs of 878 nm holograms inside the archive and leaves `<phantom>_fields.npz`:
`ratio` (view, y, x), the field with the object over the field without it, and `illumination`
(view, 2), the lateral frequencies (fy, fx) in 1/µm, and `lit`, the pixels the beam reaches; the
ratio is 1 elsewhere. The second form sends a computed object of
the same size and index step through beam propagation, holograms and this code, and compares.
"""

import argparse
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import qoraholo as qh

WAVELENGTH, N_OIL, NA = 0.878, 1.5052, 1.3
CAMERA, SIDE, VIEWS = 5.5 / 72.73, 2048, 180
CARRIER = (-460.0, 412.9)
CIRCLE = 167.9
BIN = 1 / (SIDE * CAMERA)
SMALL = 512
PIXEL = CAMERA * SIDE / SMALL
RADIUS = NA / WAVELENGTH / BIN
DARK = 0.1


def geometry() -> qh.Geometry:
    return qh.Geometry(wavelength=WAVELENGTH, n_medium=N_OIL, na=NA, pixel=PIXEL)


def field(hologram: np.ndarray, side: int = SMALL) -> np.ndarray:
    """The sideband around the carrier, so that the tilt of the illumination stays in the field."""
    return qh.extract_fields(hologram, center=CARRIER, radius=RADIUS, output_size=side)


def direction(reference: np.ndarray) -> np.ndarray:
    """Frequency (fy, fx) in 1/µm of the plane wave in a field, by the peak of its spectrum."""
    window = np.hanning(SMALL)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(reference * window[:, None] * window)))
    peak = np.array(np.unravel_index(spectrum.argmax(), spectrum.shape))
    fine = peak.astype(float)
    for axis in range(2):
        step = np.eye(2, dtype=int)[axis]
        a, b, c = (np.log(spectrum[tuple(peak + k * step)]) for k in (-1, 0, 1))
        fine[axis] += 0.5 * (a - c) / (a - 2 * b + c)
    # extract_fields moves the sideband by whole pixels.
    return (fine - SMALL // 2 + np.rint(CARRIER) - CARRIER) * BIN


def lit(reference: np.ndarray) -> np.ndarray:
    """Where the beam reaches the camera; the corners of the image are dark."""
    amplitude = ndimage.gaussian_filter(np.abs(reference), 3)
    return amplitude > DARK * np.percentile(amplitude, 90)


def level(ratio: np.ndarray, use: np.ndarray, border: int = 40) -> np.ndarray:
    """Amplitude 1 and phase 0 on the lit border, by the pixels that agree with most of it."""
    edge = use.copy()
    edge[border:-border, border:-border] = False
    values = ratio[edge]
    middle = np.exp(1j * np.angle((values / np.abs(values)).sum()))
    for _ in range(5):
        near = values[np.abs(np.angle(values / middle)) < 0.6]
        middle = np.exp(1j * np.angle((near / np.abs(near)).sum()))
    return ratio / (np.median(np.abs(near)) * middle)


def pair(sample: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    background = field(reference)
    use = lit(background)
    ratio = level(qh.field_ratio(field(sample), background), use)
    return np.where(use, ratio, 1), direction(background), use


def measured(archive: Path, phantom: str) -> list[np.ndarray]:
    folder = f"Measurement data/NIR-HT/{phantom}_high/"

    def view(k: int):
        def image(kind: str) -> np.ndarray:
            raw = file.read(names[kind][k])
            return np.asarray(Image.open(io.BytesIO(raw)).convert("F"))

        return pair(image("object"), image("reference"))

    with zipfile.ZipFile(archive) as file, ThreadPoolExecutor(4) as pool:
        every = [n for n in file.namelist() if n.startswith(folder) and n.endswith(".bmp")]
        names = {
            kind: sorted(n for n in every if f"/_{kind}_BMP/" in n)
            for kind in ("object", "reference")
        }
        assert [len(v) for v in names.values()] == [VIEWS] * 2, "views missing in the archive"
        columns = zip(*pool.map(view, range(VIEWS)), strict=True)
        ratio, illumination, use = map(np.stack, columns)
    return [ratio.astype(np.complex64), illumination, use]


def simulated(size: float = 90.0, step: float = 0.0377, views: int = 6) -> None:
    """A shell with inclusions, not the design, through the same chain."""
    nz = 400
    z, y, x = np.ogrid[-nz // 2 : nz // 2, -SMALL // 2 : SMALL // 2, -SMALL // 2 : SMALL // 2]
    away = np.sqrt((z**2 + y**2 + x**2).astype(np.float32)) * PIXEL
    volume = np.where(away < size / 2, step, 0).astype(np.float32)
    volume[away < size / 2 - 9] = 0.009
    rng = np.random.default_rng(0)
    for centre in rng.normal(size=(40, 3)):
        centre = centre / np.linalg.norm(centre) * (size / 2 - 4.5) / PIXEL
        near = (z - centre[0]) ** 2 + (y - centre[1]) ** 2 + (x - centre[2]) ** 2
        volume[near < (2.5 / PIXEL) ** 2] = 0.022
    volume = ndimage.gaussian_filter(volume, 0.7) + N_OIL
    angle = np.arange(views) * 2 * np.pi / views + 0.1
    true = np.rint(CIRCLE * np.stack([np.sin(angle), np.cos(angle)], 1)) * BIN
    ratio = qh.bpm_forward(volume, true, geometry(), backend="cuda")

    row, column = np.mgrid[:SIDE, :SIDE] - SIDE // 2
    small = np.mgrid[:SMALL, :SMALL] - SMALL // 2
    for k in range(views):
        fy, fx = true[k] / BIN
        tilt = np.exp(2j * np.pi * (fy * small[0] + fx * small[1]) / SMALL)
        images = []
        for wave in (ratio[k] * tilt, tilt):
            large = np.zeros((SIDE, SIDE), complex)
            part = slice((SIDE - SMALL) // 2, (SIDE + SMALL) // 2)
            large[part, part] = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(wave)))
            large = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(large))) * (SIDE / SMALL) ** 2
            beam = np.exp(-2j * np.pi * (CARRIER[0] * row + CARRIER[1] * column) / SIDE)
            image = np.abs(large + beam) ** 2
            image = np.rint(rng.poisson(image / image.max() * 1e4) / 1e4 * 230)
            images.append(image.astype(np.float32))
        found, where, use = pair(*images)
        want = level(ratio[k], use)
        error = np.linalg.norm(found - want) / np.linalg.norm(want - 1)
        print(
            f"view {k}: error of the ratio {error:.4f} of its scattered part, "
            f"direction off by {np.abs(where - true[k]).max() / BIN:.3f} bins, largest phase "
            f"{qh.unwrap(np.angle(want).astype(np.float32)).max():.1f} rad",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive", type=Path, nargs="?")
    parser.add_argument("out", type=Path)
    parser.add_argument("phantom", choices=("MLO", "MTLO"))
    parser.add_argument("--simulate", action="store_true")
    a = parser.parse_args()
    if a.simulate:
        return simulated()
    ratio, illumination, use = measured(a.archive, a.phantom)
    np.savez(a.out / f"{a.phantom}_fields.npz", ratio=ratio, illumination=illumination, lit=use)
    radius = np.hypot(*illumination.T) / BIN
    phase = qh.unwrap(np.angle(ratio[:: VIEWS // 6]).astype(np.float32))
    print(a.phantom, ratio.shape, f"pixel {PIXEL:.4f} µm")
    print(f"lit: {use.mean():.3f} of the pixels, least in a view {use.mean((1, 2)).min():.3f}")
    print(f"directions: radius {radius.mean():.2f} bins, spread {radius.std():.2f}")
    print("phase, 1st, 50th and 99th percentile of six views (rad)")
    for p in phase:
        print("  ", np.round(np.percentile(p, (1, 50, 99)), 1).tolist())
    print(f"amplitude 1st and 99th percentile {np.percentile(np.abs(ratio), (1, 99)).round(2)}")


if __name__ == "__main__":
    main()
