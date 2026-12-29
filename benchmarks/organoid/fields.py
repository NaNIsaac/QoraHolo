"""Field ratios and illumination directions of one organoid phantom from its raw holograms.

    python benchmarks/organoid/fields.py <Measurement data.zip> <output folder> MLO
    python benchmarks/organoid/fields.py --simulate <output folder> MLO

Reads the 180 pairs of 878 nm holograms inside the archive and leaves `<phantom>_fields.npz`:
`ratio` (view, y, x), the field with the object over the field without it, and `illumination`
(view, 2), the lateral frequencies (fy, fx) in 1/µm, `lit`, the pixels the beam reaches (the
ratio is 1 elsewhere), and `cut`, the views in which the object runs out of them.

The second form sends a computed object of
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
CUT = 0.05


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


def level(ratio: np.ndarray, use: np.ndarray, border: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude 1 and phase 0 beside the object, and the tilt that was taken out for it.

    Between the two exposures the beam turns by a fraction of a bin. The phase plane is fitted on
    the lit pixels near the edge that agree with most of them; its slope, in 1/µm, belongs to the
    direction of the illumination.
    """
    edge = ndimage.distance_transform_edt(np.pad(use, 1))[1:-1, 1:-1]
    edge = use & (edge > 3) & (edge <= border)
    wave = np.exp(1j * np.angle(ratio))
    rows, columns = np.nonzero(edge)
    at = np.stack([rows, columns]) - SMALL / 2
    values = wave[edge]
    slopes = np.arange(-1.5, 1.51, 0.1) / SMALL
    phasors = [np.exp(-2j * np.pi * np.outer(slopes, a)) for a in at[:, ::7]]
    peaks = np.abs((phasors[0] * values[::7]) @ phasors[1].T)
    y, x = np.unravel_index(peaks.argmax(), peaks.shape)
    slope = np.array([slopes[y], slopes[x]])
    offset = np.angle((values * np.exp(-2j * np.pi * slope @ at)).sum())
    for _ in range(10):
        left = np.angle(values * np.exp(-1j * (2 * np.pi * slope @ at + offset)))
        near = np.abs(left) < 0.6
        design = np.c_[2 * np.pi * at[:, near].T, np.ones(near.sum())]
        change = np.linalg.lstsq(design, left[near], rcond=None)[0]
        slope, offset = slope + change[:2], offset + change[2]
    grid = np.mgrid[:SMALL, :SMALL] - SMALL / 2
    plane = np.exp(1j * (2 * np.pi * np.tensordot(slope, grid, 1) + offset))
    return ratio / (np.median(np.abs(ratio[edge][near])) * plane), slope / PIXEL


def reach(ratio: np.ndarray, use: np.ndarray) -> float:
    """Share of the rim of the lit area, 4 to 15 pixels wide, where the object still shows."""
    weight = np.maximum(ndimage.gaussian_filter(use.astype(float), 3), 1e-3)
    parts = [ndimage.gaussian_filter(p * use, 3) / weight for p in (ratio.real - 1, ratio.imag)]
    inside = ndimage.distance_transform_edt(np.pad(use, 1))[1:-1, 1:-1]
    rim = (inside > 3) & (inside <= 15)
    return float((np.hypot(*parts)[rim] > 0.75).mean())


def pair(sample: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    background = field(reference)
    use = lit(background)
    ratio, tilt = level(qh.field_ratio(field(sample), background), use)
    return np.where(use, ratio, 1), direction(background) + tilt, use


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
        turn = np.array([0.15, -0.1]) * (-1) ** k
        drift = np.exp(2j * np.pi * np.tensordot(turn, small, 1) / SMALL + 0.8j)
        images = []
        for wave in (ratio[k] * tilt * drift, tilt):
            large = np.zeros((SIDE, SIDE), complex)
            part = slice((SIDE - SMALL) // 2, (SIDE + SMALL) // 2)
            large[part, part] = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(wave)))
            large = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(large))) * (SIDE / SMALL) ** 2
            beam = np.exp(-2j * np.pi * (CARRIER[0] * row + CARRIER[1] * column) / SIDE)
            image = np.abs(large + beam) ** 2
            image = np.rint(rng.poisson(image / image.max() * 1e4) / 1e4 * 230)
            images.append(image.astype(np.float32))
        found, where, use = pair(*images)
        want = np.where(use, level(ratio[k], use)[0], 1)
        error = np.linalg.norm(found - want) / np.linalg.norm(want - 1)
        off = np.abs(where - true[k] - turn * BIN).max() / BIN
        print(
            f"view {k}: error of the ratio {error:.4f} of its scattered part, "
            f"direction off by {off:.3f} bins, largest phase "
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
    share = np.array([reach(*view) for view in zip(ratio, use, strict=True)])
    np.savez(
        a.out / f"{a.phantom}_fields.npz",
        ratio=ratio,
        illumination=illumination,
        lit=use,
        cut=share > CUT,
    )
    print(f"views with the object on more than {CUT:.0%} of the rim: {(share > CUT).sum()}")
    print("  numbered from 1:", (np.flatnonzero(share > CUT) + 1).tolist())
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
