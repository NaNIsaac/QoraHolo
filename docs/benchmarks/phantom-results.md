# Results on the measured phantom

Volumes made with QoraHolo from the measured projections of zenodo 7233563, scored by the rules in
[phantom-protocol.md](phantom-protocol.md). The commands that give these tables from the public record
are in [benchmarks/phantom](../../benchmarks/phantom/README.md). A volume wins if it beats the best published value at
633 nm on all three of S1, nucleus contrast and NCC.

## Multi-slice, 2026-12-29: a win, with limits

At 633 nm the multi-slice volume beats the best published value on all three measures, in every
fitted pose and for every changed design. It is one phantom from one group, measured once per
wavelength, and the inside of the cell is still far from resolved: the nucleus contrast is a fifth of
the designed one, and the nucleus stands out from its surroundings no more than in the published
volumes, because the lead in contrast comes from less shading across the cell. The volume was scored
once, with settings listed before the run.

| 633 nm | S1, index RMSE | nucleus contrast | NCC | NCC inside the cell | all three? |
|---|---:|---:|---:|---:|---|
| **to beat** | **< 0.0089** | **> 0.0010** | **> 0.533** | | |
| **multi-slice** | **0.0084** | **0.0020** | **0.581** | **0.26** | **yes** |
| best published value | 0.0089 | 0.0010 | 0.534 | 0.19 | from two volumes |
| blank cell, no content | 0.0051 | 0 | 0.865 | 0 | no, contrast |
| design | 0 | 0.0101 | 1 | 1 | |

| Multi-slice minus the best published, 633 nm | pose 1 | pose 2 | pose 3 | range of the score over the poses |
|---|---:|---:|---:|---:|
| S1, MSBP-E | -0.00048 | -0.00048 | -0.00053 | 0.00009 |
| nucleus contrast, GPSC | +0.00114 | +0.00107 | +0.00104 | 0.00014 |
| NCC, MSBP-E | +0.044 | +0.044 | +0.051 | 0.009 |

S1 is also below that of MSBP-E for every changed design, by 0.0003 to 0.0007, in all three poses.

At 835 nm, not used for the rule: S1 0.0080, nucleus contrast 0.0027, NCC 0.624, NCC inside the cell
0.32. S1 and NCC are ahead of every published volume in all three poses, the contrast is behind that
of MSBP-I (0.0045).

The limits in detail:

- **The cell is still far from resolved.** The contrast is a fifth of the designed 0.0101, and a
  blank cell of the right shape still has a lower S1 and a higher NCC.
- **One phantom, one group.** Nothing here shows that the order of the methods holds for another
  sample or another instrument.
- **The nucleus does not stand out more than in the published volumes.** The nucleus mask was turned
  and mirrored to 23 wrong places in the cell (first pose, nucleus with its nucleoli and lines). The
  true place gives the highest contrast in every volume except MSBP-I at 633 nm, where one wrong place
  is slightly higher, so the signal belongs to the nucleus. How far
  it lies above the mean of the wrong places is about the same for the multi-slice volume, MSBP-E and
  GPSC; at 633 nm MSBP-I is ahead of all of them. The lead in contrast therefore comes from less
  shading across the cell. The large contrast of MSBP-I at 835 nm is mostly shading too. This check was
  added after the score and is not part of the rule.

  | Contrast above the mean of the wrong places | 633 nm | 835 nm |
  |---|---:|---:|
  | multi-slice | 0.0023 | 0.0025 |
  | Rytov, TV | 0.0018 | 0.0019 |
  | Rytov, Gerchberg-Papoulis | 0.0022 | 0.0023 |
  | published GPSC | 0.0022 | 0.0023 |
  | published MSBP-E | 0.0025 | 0.0025 |
  | published MSBP-I | 0.0035 | 0.0014 |

- One measurement per wavelength: what noise in the projections does to the scores is not known.
- The solver had not settled: the held-out residual was still falling at 30 iterations, the most the
  listed settings allow.

Settings chosen on the held-out projections at both wavelengths: start from Rytov with TV, TV weight
0.01, 30 iterations. Relative field error of the held-out projections: 0.38 to 0.29 at 633 nm, 0.33
to 0.30 at 835 nm. Time on an RTX 5070 for the volume from all projections: 194 s at 633 nm, 118 s at
835 nm; with all seven settings 15 and 9 minutes.

## First order (Rytov), 2026-12-29: no win

| 633 nm | S1, index RMSE | nucleus contrast | NCC | NCC inside the cell | all three? |
|---|---:|---:|---:|---:|---|
| **to beat** | **< 0.0089** | **> 0.0010** | **> 0.533** | | |
| Rytov, TV | 0.0095 | 0.0009 | 0.527 | 0.17 | no, misses all three |
| Rytov, Gerchberg-Papoulis | 0.0106 | -0.0002 | 0.414 | 0.12 | no, misses all three |
| published GPSC | 0.0106 | 0.0010 | 0.380 | 0.12 | |
| published MSBP-E | 0.0089 | 0.0006 | 0.534 | 0.19 | |
| published MSBP-I | 0.0151 | -0.0012 | 0.408 | 0.13 | |
| blank cell, no content | 0.0051 | 0 | 0.865 | 0 | no, contrast |
| design | 0 | 0.0101 | 1 | 1 | |

| 835 nm, not used for the rule | S1, index RMSE | nucleus contrast | NCC | NCC inside the cell |
|---|---:|---:|---:|---:|
| Rytov, TV | 0.0082 | 0.0021 | 0.624 | 0.27 |
| Rytov, Gerchberg-Papoulis | 0.0092 | 0.0009 | 0.500 | 0.19 |
| published GPSC | 0.0100 | 0.0016 | 0.445 | 0.18 |
| published MSBP-E | 0.0086 | 0.0011 | 0.568 | 0.22 |
| published MSBP-I | 0.0105 | 0.0045 | 0.418 | 0.18 |
| blank cell, no content | 0.0051 | 0 | 0.865 | 0 |

At 835 nm, where the phantom scatters less, the TV volume is ahead of every published volume in S1
and NCC, and behind MSBP-I in nucleus contrast. At both wavelengths the QoraHolo volumes show about
a fifth of the designed contrast or less.

Averages over the three fitted poses. How far each score moves between the poses (largest minus
smallest):

| | S1, 633 nm | contrast, 633 nm | NCC, 633 nm | S1, 835 nm | contrast, 835 nm | NCC, 835 nm |
|---|---:|---:|---:|---:|---:|---:|
| Rytov, TV | 0.00012 | 0.00015 | 0.010 | 0.00009 | 0.00002 | 0.014 |
| Rytov, Gerchberg-Papoulis | 0.00003 | 0.00011 | 0.004 | 0.00006 | 0.00005 | 0.009 |
| published GPSC | 0.00002 | 0.00004 | 0.004 | 0.00006 | 0.00007 | 0.009 |
| published MSBP-E | 0.00004 | 0.00009 | 0.002 | 0.00002 | 0.00004 | 0.003 |
| published MSBP-I | 0.00007 | 0.00006 | 0.002 | 0.00010 | 0.00008 | 0.016 |

All volumes are scored in the same three poses, so a difference counts as real here only if it has
the same sign in every pose. The TV volume against the published volume that sets each limit:

| Rytov, TV, minus the best published | pose 1 | pose 2 | pose 3 | |
|---|---:|---:|---:|---|
| S1 at 633 nm, MSBP-E | +0.00059 | +0.00056 | +0.00051 | worse |
| contrast at 633 nm, GPSC | +0.00003 | -0.00005 | -0.00007 | cannot be told apart |
| NCC at 633 nm, MSBP-E | -0.0098 | -0.0086 | -0.0022 | slightly worse |
| S1 at 835 nm, MSBP-E | -0.00046 | -0.00038 | -0.00041 | better |
| contrast at 835 nm, MSBP-I | -0.00244 | -0.00236 | -0.00239 | worse |
| NCC at 835 nm, MSBP-E | +0.062 | +0.050 | +0.054 | better |

These ranges cover the pose only. There is one measurement per wavelength, so what noise in the
projections does to the scores is not known. For every changed design the S1 of the TV volume stays
above that of MSBP-E at 633 nm and below it at 835 nm.

- Settings chosen on the held-out projections: the stored phase, TV weight 0.01 with 20 iterations at
  both wavelengths, Gerchberg-Papoulis with 20 iterations at 633 nm and 10 at 835 nm. Relative field
  error of the held-out projections: 0.38 and 0.43 at 633 nm, 0.33 and 0.35 at 835 nm, 1 for an empty
  volume.
- Phase unwrapped by QoraHolo from the wrapped field was far worse at 633 nm: 0.88 at best.
- Reconstruction from all projections on an RTX 5070: TV 3.2 s at 633 nm (646 × 646 × 256) and 1.4 s
  at 835 nm (470 × 470 × 194); Gerchberg-Papoulis 0.8 s and 0.3 s.
- Ties to MSBP-E through the rods: 0.80 to 0.89, scale within 0.7 % of 1 on every axis.
