# Results on the measured phantom

Volumes made with QoraHolo from the measured projections of zenodo 7233563, scored by the rules in
[phantom-protocol.md](phantom-protocol.md). A volume wins if it beats the best published value at
633 nm on all three of S1, nucleus contrast and NCC.

## First order (Rytov), 2026-12-29: no win

| 633 nm | S1, index RMSE | nucleus contrast | NCC | NCC inside the cell | all three? |
|---|---:|---:|---:|---:|---|
| **to beat** | **< 0.0089** | **> 0.0010** | **> 0.533** | | |
| Rytov, TV | 0.0095 | 0.0009 | 0.527 | 0.17 | no, misses all three |
| Rytov, Gerchberg-Papoulis | 0.0106 | -0.0002 | 0.414 | 0.12 | no, misses all three |
| published GPSC | 0.0106 | 0.0010 | 0.378 | 0.12 | |
| published MSBP-E | 0.0089 | 0.0006 | 0.534 | 0.19 | |
| published MSBP-I | 0.0151 | -0.0012 | 0.406 | 0.13 | |
| blank cell, no content | 0.0051 | 0 | 0.865 | 0 | no, contrast |
| design | 0 | 0.0101 | 1 | 1 | |

| 835 nm, not used for the rule | S1, index RMSE | nucleus contrast | NCC | NCC inside the cell |
|---|---:|---:|---:|---:|
| Rytov, TV | 0.0082 | 0.0021 | 0.624 | 0.27 |
| Rytov, Gerchberg-Papoulis | 0.0092 | 0.0009 | 0.500 | 0.19 |
| published GPSC | 0.0100 | 0.0016 | 0.451 | 0.18 |
| published MSBP-E | 0.0086 | 0.0011 | 0.568 | 0.22 |
| published MSBP-I | 0.0105 | 0.0045 | 0.430 | 0.19 |
| blank cell, no content | 0.0051 | 0 | 0.865 | 0 |

At 835 nm, where the phantom scatters less, the TV volume is ahead of every published volume in S1
and NCC, and behind MSBP-I in nucleus contrast. At both wavelengths the QoraHolo volumes show about
a fifth of the designed contrast or less.

Averages over the three fitted poses. Between the poses S1 moves by at most 0.00012, the contrast by
0.00015 and the NCC by 0.015, so the TV volume's distance from the contrast and NCC limits at 633 nm
is within the uncertainty of the pose, its distance in S1 is not. For every changed design its S1
stays above that of MSBP-E at 633 nm and below it at 835 nm.

- Settings chosen on the held-out projections: the stored phase, TV weight 0.01 with 20 iterations at
  both wavelengths, Gerchberg-Papoulis with 20 iterations at 633 nm and 10 at 835 nm. Relative field
  error of the held-out projections: 0.38 and 0.43 at 633 nm, 0.33 and 0.35 at 835 nm, 1 for an empty
  volume.
- Phase unwrapped by QoraHolo from the wrapped field was far worse at 633 nm: 0.88 at best.
- Reconstruction from all projections on an RTX 5070: TV 3.2 s at 633 nm (646 × 646 × 256) and 1.4 s
  at 835 nm (470 × 470 × 194); Gerchberg-Papoulis 0.8 s and 0.3 s.
- Ties to MSBP-E through the rods: 0.80 to 0.89, scale within 0.7 % of 1 on every axis.
