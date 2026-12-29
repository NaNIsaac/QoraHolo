# Measured phantom benchmark

Reconstructs a measured, 3D-printed cell phantom from public projections and scores the result beside
the three reconstructions its authors published. The data are
[Zenodo 7233563](https://zenodo.org/records/7233563) (CC BY 4.0, 1.5 GB), described in
[Krauze et al. 2022](https://arxiv.org/abs/2208.09311).

- [Protocol](../../docs/benchmarks/phantom-protocol.md): scores, registration, the rule for a win, the
  candidate settings, and every amendment with its reason.
- [Results](../../docs/benchmarks/phantom-results.md)

## Run it

Needs Python 3.12 or later, an NVIDIA GPU with 12 GB for the reconstructions, and QoraHolo built with
the CUDA backend ([Quick start](../../README.md#quick-start)). Scoring alone needs neither the GPU nor
QoraHolo. The scripts import each other from their own folder, so run them without `python -I`.

Get the record and check it:

```sh
python benchmarks/phantom/download.py data/7233563
```

Reconstruct, first order and then multi-slice. The second starts from the setting that the first one
chose. Both write into the output folder:

```sh
mkdir -p out
python benchmarks/phantom/first_order.py data/7233563 out 633
python benchmarks/phantom/multi_slice.py data/7233563 out 633
```

Score the published volumes and every volume in the output folder:

```sh
uv run --no-project --with numpy --with scipy python benchmarks/phantom/score.py data/7233563 out 633
```

`835` in place of `633` does the other wavelength. With an empty output folder `score.py` prints the
published volumes alone.

## Files

| File | What it does |
|---|---|
| `download.py` | downloads the record and compares every file with its MD5 |
| `register.py` | reads design and published volumes, finds the cell target, fits poses |
| `first_order.py` | Rytov with Gerchberg-Papoulis and TV, settings chosen on held-out projections |
| `multi_slice.py` | multi-slice beam propagation from the best first-order start, same choice |
| `score.py` | the scores, pose by pose, and the check with the nucleus mask at wrong places |
| `poses.json` | the three fitted poses per wavelength; `score.py --fit-poses` fits them again |
