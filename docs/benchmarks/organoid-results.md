# Results on the organoid phantoms

Volumes made with QoraHolo from the raw 878 nm holograms of zenodo 11242045, scored by the rules in
[organoid-protocol.md](organoid-protocol.md). The benchmark is won only if both phantoms are won.

## 2026-12-29: not won. MTLO is ahead, MLO is behind

The benchmark is not won. For MTLO the multi-slice volume beats the published 878 nm volume on index
error, lumen contrast and correlation with the design, in every pose and for every changed design.
For MLO it is behind on all three, in every pose. MTLO is one phantom, printed and measured once by one group,
and its lead comes from a second scoring: the first had a fault in our registration and showed no
lead on either phantom. Both scorings are below.

| Second scoring, the result | S1, index RMSE | lumen contrast | NCC | NCC inside | mass ratio | ahead by the rule |
|---|---:|---:|---:|---:|---:|---|
| **MTLO, published 878 nm** | 0.0088 | 0.0311 | 0.793 | 0.746 | 0.92 | |
| **MTLO, multi-slice** | **0.0081** | **0.0349** | **0.835** | 0.794 | 0.97 | **yes** |
| MTLO, Rytov with Gerchberg-Papoulis | 0.0097 | 0.0344 | 0.770 | 0.718 | 0.99 | no |
| MTLO, Rytov with TV | 0.0097 | 0.0345 | 0.774 | 0.717 | 1.02 | no |
| MTLO, blank shape | 0.0100 | 0 | 0.636 | 0 | 1.00 | |
| MTLO, design | 0 | 0.0347 | 1 | 1 | 1 | |
| **MLO, published 878 nm** | 0.0155 | 0.0085 | 0.413 | 0.398 | 0.60 | |
| **MLO, multi-slice, all views** | 0.0187 | 0.0027 | 0.187 | 0.148 | 0.45 | **no** |
| MLO, multi-slice without the cut-off views | 0.0192 | 0.0045 | 0.262 | 0.250 | 0.39 | no |
| MLO, Rytov with Gerchberg-Papoulis | 0.0200 | 0.0018 | 0.141 | 0.108 | 0.38 | no |
| MLO, Rytov with TV | 0.0196 | 0.0011 | 0.107 | 0.066 | 0.45 | no |
| MLO, blank shape | 0.0125 | 0 | 0.388 | 0 | 1.00 | |
| MLO, design | 0 | 0.0284 | 1 | 1 | 1 | |

| Multi-slice minus published | pose 1 | pose 2 | pose 3 |
|---|---:|---:|---:|
| MTLO, S1 | -0.0007 | -0.0007 | -0.0007 |
| MTLO, lumen contrast | +0.0038 | +0.0038 | +0.0038 |
| MTLO, NCC | +0.043 | +0.043 | +0.043 |
| MLO, S1 | +0.0032 | +0.0031 | +0.0032 |
| MLO, lumen contrast | -0.0058 | -0.0057 | -0.0058 |
| MLO, NCC | -0.227 | -0.224 | -0.226 |

For the changed designs the S1 of MTLO is ahead by at least 0.0004. The multi-slice volume of MTLO is
also better than the blank shape on every measure. For MLO the blank shape has a lower S1 than the
published volume, so S1 alone would say little about that phantom.

## Why MLO is behind

- **The phase of the MLO fields cannot be unwrapped reliably.** Points around which the wrapped phase
  does not close, where the result depends on the path, are 5.6 per 1000 pixels of the object in the
  median view, against 0.7 for MTLO. The fields that enter the first-order model are therefore wrong
  in places, and its volumes describe the held-out views worse than an empty volume (error 1.39
  against 1).
- **The multi-slice run starts from there and did not converge.** Its held-out error is 0.87 after 30
  iterations, the most the listed settings allow, and was still falling. For MTLO it is 0.28.
- **97 of the 180 views are cut off** at the edge of the lit field: 1 to 42, 44, 46 to 64 and 146 to
  180. Without them contrast and NCC are better and S1 is worse, still behind the published volume.
  The other views have as many of the points above, so this is not the main cause.

The first two points are measured on the fields and the held-out views. That a better start would be
enough to win is not shown.

## Limits

- MTLO is one phantom, one print and one measurement from one group.
- The poses come from fitting the published volume on the design, and our volumes are tied to the
  published one. That favours the published volume, if anything.
- The published volumes were made with one more view, along the axis, that the record does not hold.
- The published volume of MLO fits 21 to 22 % shorter along the axis than the design. Part of that may
  be the fit following noise.
- What noise in the holograms does to the scores is not known.

## First scoring and the change after it

In the first scoring the registration of our volumes to the published one allowed quarter turns and
10° around them. Our volumes are turned by about 243° to 245°, so the three ties of MTLO stopped at the
limit, and those of MLO disagreed about which way is up.

| First scoring, faulty tie | S1 | lumen contrast | NCC | NCC of the tie | NCC of the tie, second scoring |
|---|---:|---:|---:|---:|---:|
| MTLO, multi-slice | 0.0123 | 0.0280 | 0.644 | 0.900 | 0.978 |
| MTLO, Rytov with Gerchberg-Papoulis | 0.0125 | 0.0286 | 0.634 | 0.910 | 0.989 |
| MTLO, Rytov with TV | 0.0123 | 0.0292 | 0.650 | 0.909 | 0.979 |
| MLO, multi-slice, all views | 0.0190 | 0.0005 | 0.081 | 0.479 | 0.608 |
| MLO, multi-slice without the cut-off views | 0.0200 | 0.0000 | 0.053 | 0.418 | 0.515 |
| MLO, Rytov with Gerchberg-Papoulis | 0.0190 | -0.0009 | 0.028 | 0.483 | 0.651 |
| MLO, Rytov with TV | 0.0199 | -0.0007 | 0.030 | 0.433 | 0.553 |

The change was made **after these scores were seen**. It lets the registration search every turn. The
registration reads the published volume and not the design, and it was checked before the second
scoring on published volumes moved by a known amount (points within 0.11 µm). Volumes, settings,
poses, regions and the rule stayed the same. In the second scoring all seven volumes, of both
phantoms, come out with the same flip, the same mirror and a turn of 242° to 245°, as one instrument
should give.

## The values to beat were scored twice as well

The regions of the protocol were changed **after the published volumes had been scored and before any
volume of ours existed**: the design has several index levels, and the first regions held 47 and 19
lumen voxels. The rule for a win did not change.

| Published 878 nm | S1 | lumen contrast | NCC |
|---|---:|---:|---:|
| MLO, first regions | 0.0197 | 0.0098 | 0.303 |
| MLO, regions that apply | 0.0155 | 0.0085 | 0.413 |
| MTLO, first regions | 0.0089 | 0.0201 | 0.729 |
| MTLO, regions that apply | 0.0088 | 0.0311 | 0.793 |

## Settings and time

Chosen on the held-out views among the settings listed before the first reconstruction, on an RTX 5070:

| | first order | multi-slice | held-out error | all views | all settings |
|---|---|---|---:|---:|---:|
| MTLO | Gerchberg-Papoulis, 40 iterations | TV weight 0.1, 30 iterations | 0.70 to 0.28 | 99 s | 7.5 min |
| MLO | no solver | TV weight 0.3, 30 iterations | 1.39 to 0.87 | 99 s | 8 min |
