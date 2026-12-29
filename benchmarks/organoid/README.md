# Organoid phantom benchmark

Reconstructs two measured, 3D-printed organoid phantoms from their raw 878 nm holograms and scores the
volumes beside the ones published with them. The data are
[Zenodo 11242045](https://zenodo.org/records/11242045) (CC BY 4.0, 8.3 GB), described in
[arXiv 2409.16888](https://arxiv.org/abs/2409.16888).

- [Protocol](../../docs/benchmarks/organoid-protocol.md): scores, registration, the rule for a win, the
  candidate settings, and every amendment with its reason.
- [Results](../../docs/benchmarks/organoid-results.md): ahead for one phantom, behind for the other.

## Run it

Needs Python 3.12 or later with numpy, scipy, h5py and pillow, an NVIDIA GPU with 12 GB, and QoraHolo
built with the CUDA backend ([Quick start](../../README.md#quick-start)). Scoring needs neither the GPU
nor QoraHolo. The scripts import each other from their own folder, so run them without `python -I`.

Download the two files of the record into `data/11242045`. The archive is read in place and need not
be unpacked. Their MD5 sums:

```text
1d709d8436ccb93fcf0be23d0f6cb5bd  3D refractive index reconstructions.mat
e80a6eadc862fbfaaf468e36dbe330f0  Measurement data.zip
```

Holograms to fields, first order, multi-slice, for `MTLO` and then the same for `MLO`:

```sh
mkdir -p out
python benchmarks/organoid/fields.py "data/11242045/Measurement data.zip" out MTLO
python benchmarks/organoid/first_order.py out MTLO
python benchmarks/organoid/multi_slice.py out MTLO
```

Score the published volumes and every volume in the output folder:

```sh
python benchmarks/organoid/score.py "data/11242045/3D refractive index reconstructions.mat" out/scores.json --own out
```

Without `--own` it prints the published volumes alone. `fields.py --simulate out MTLO` sends a computed
object through the hologram step and prints the errors.

## Files

| File | What it does |
|---|---|
| `fields.py` | field ratios, illumination directions, lit pixels and cut-off views from the holograms |
| `first_order.py` | Rytov with Gerchberg-Papoulis and TV, settings chosen on held-out views |
| `multi_slice.py` | multi-slice beam propagation from the best first-order start, same choice |
| `start.py`, `longer.py` | multi-slice from other starts, then with more iterations: later runs outside the rule, see the protocol |
| `score.py` | fits the poses, ties our volumes to the published one, prints the scores pose by pose |
