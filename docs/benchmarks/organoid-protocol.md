# Organoid phantom benchmark: protocol

Written before any volume of these data was scored by the measures below and before any reconstruction of them with QoraHolo. Later changes go under [Amendments](#amendments) with their date and reason; the text above them stays.

## Data

[Zenodo 11242045](https://zenodo.org/records/11242045), described in [arXiv 2409.16888](https://arxiv.org/abs/2409.16888) and Biocybern. Biomed. Eng. 45 (2025) 247: 3D-printed phantoms of two organoids, MLO and MTLO, each with a low and a high index contrast, measured with three instruments. The record holds the designed index step, the index step published for each instrument, all on one grid of 480 × 480 × 120 voxels of 0.25 × 0.25 × 1 µm, and the raw camera images. For the two holographic instruments these are off-axis holograms with the object and without it, so the benchmark starts at the hologram and not at a phase map.

**The high-contrast phantoms measured with the 878 nm instrument (NIR-HT) decide the benchmark**, for these reasons:

- The low-contrast designs have empty lumens, but every instrument sees material there; the authors name resin left inside. The design is not a truth for them.
- For high contrast the design is the printed object: its fine structure correlates with the measured volumes and not with the design mirrored, turned or exchanged for the other phantom. The published mass ratios are reproduced from the files within 2 points.
- The 878 nm holograms are regular (below). At 632 nm only 52 of 90 views lie on one circle of illumination directions, at least one shows almost no fringes, and the aperture edge lies beyond the sampling limit of the camera. The third instrument records intensities, for which QoraHolo has no model.

## What the 878 nm holograms show

Read from the images without the object, both phantoms alike: 180 views, all on one circle of radius 1.084 µm⁻¹ around the carrier, an illumination of 39.2° in the oil (n = 1.5052), 2.0° apart. The camera pixel is 0.0756 µm in the sample. The preprint gives a detection aperture of 1.3 and one more view along the axis, which the record does not hold.

The design has an index step of 0.0377 and a largest optical path along the axis of 3.2 µm (23 rad) for MLO and 2.4 µm (17 rad) for MTLO. That is far beyond a first-order model.

## Known uncertainty of the truth

The preprint gives an expanded index uncertainty of 0.0014 (k = 2) and none for the geometry. It says that the design does not account for shrinkage. The changed designs below use 0.0014 for the index and 0.25 µm, one lateral voxel, for the position of every surface and for a shift along each axis.

## Registration

1. The published 878 nm volume is fitted on the design: three shifts, three rotations, one scale per axis (within 12 %), highest normalised cross-correlation (NCC), from three different starts. This gives three poses per phantom.
2. Every volume of ours is tied to the published 878 nm volume, not to the design, by the same kind of fit. The design plays no part in the tie. This favours the published volume, if anything.
3. All volumes are scored in the same three poses. A difference counts only if it has the same sign in all three.

## Scores

The region is the outline of the design with its lumens filled, plus 1 µm around it. Volumes are interpolated linearly onto the grid of the design.

| | Measure | Definition |
|---|---|---|
| S1 | index RMSE | root mean square of the step minus the designed step |
| C | lumen contrast | mean step in the material minus mean step in the lumens, both at least 1 µm away from any surface; 0.0377 in the design |
| NCC | correlation | with the design over the region |

Beside them, not as a condition: the NCC inside the outline, the mass ratio, the seconds on a named GPU, and the **blank shape**, the filled outline with one index, its mean. The blank shape is shown in every table because S1 and NCC reward an outline without content.

## Rule for a win

For one phantom, a volume wins if it beats the published 878 nm volume on S1, lumen contrast and NCC in all three poses, and on S1 for every changed design as well. The benchmark is won only if both phantoms are won with the same procedure for choosing settings. The published 632 nm volumes and those of the third instrument are shown for information; if one of them is better than the 878 nm volume on a measure, that is said beside the result.

Our volumes are reported with the same numbers whether they win or not, once per phantom.

## Choosing settings

Every tenth view is held out (18 of 180). Settings are compared by the relative error of the held-out fields, computed from the volume by beam propagation, and the design is not read. The candidates are listed here before the run. The kept setting is run on all views and scored once.

## Order

1. Score the published volumes and write down the values to beat.
2. Holograms to fields: carrier and directions from the images without the object, field ratio with and without the object. Check on a simulated phantom of the same size and index step that the chain returns it.
3. First order, for the record and as a start.
4. Multi-slice beam propagation.
5. What the measured data turn out to need, one change at a time.

## Stop rule

If the multi-slice volumes do not win after step 4, the reason is written down before anything in step 5 is tried, and every later result says that it came after a first attempt that did not win.

## Known before this was written

The published volumes had been opened: their total masses, their correlation with the design in fine structure, and sections of them had been looked at. S1, contrast and NCC over the region had not been computed.

## Amendments

### 2026-12-29: the design has several index levels, regions and fit limits

Made after a first scoring of the published volumes and before any reconstruction of these data with QoraHolo. That first run showed three errors in the text above:

- **The designs are not one index with empty lumens.** The dense material has a step of 0.0377 and the nuclei about 0.022. The large lumen of MLO is designed with about 0.009, and the lumens of MTLO open to the outside. Filling enclosed holes found 47 lumen voxels in MLO and 19 in MTLO.
- **The published 878 nm volume of MLO is shorter along the axis than the design by more than the 12 % allowed**, so its fit stopped at the limit.
- The volumes of the other two instruments could not be tied to the 878 nm volume: the fits turned one of them by more than 35°.

What applies from here on:

- Outline: every voxel with a designed step above 0.005, closed over gaps of up to 8 µm, with enclosed holes filled. The region is this outline plus 1 µm.
- Lumen contrast C: mean step where the design is above 0.03, minus mean step inside the outline where the design is below 0.0125, both at least 1 µm from any voxel outside their class. In the design it is 0.0284 for MLO and 0.0347 for MTLO, not 0.0377.
- Limits of the fits: 15 µm, 10°, 25 % for the axial scale and 12 % for the lateral scales.
- The volumes of the other two instruments get one fit of their own on the design. They are shown for information, and some of these fits end at a limit.

The rule for a win, the changed designs and the three poses stay as they were.

The first scoring of the published 878 nm volumes, with the regions and limits as first written, beside the one that applies:

| Phantom | Scoring | S1 | C | NCC | NCC inside | Mass ratio | Lumen voxels |
|---|---|---|---|---|---|---|---|
| MLO | first | 0.0197 | 0.0098 | 0.303 | 0.199 | 0.49 | 47 |
| MLO | applies | 0.0155 | 0.0085 | 0.413 | 0.398 | 0.60 | 3,530,118 |
| MLO, blank shape | first | 0.0065 | 0 | 0.857 | 0 | 0.98 | |
| MLO, blank shape | applies | 0.0125 | 0 | 0.388 | 0 | 1.00 | |
| MTLO | first | 0.0089 | 0.0201 | 0.729 | 0.580 | 0.91 | 19 |
| MTLO | applies | 0.0088 | 0.0311 | 0.793 | 0.746 | 0.92 | 79,367 |
| MTLO, blank shape | first | 0.0052 | 0 | 0.905 | 0 | 0.97 | |
| MTLO, blank shape | applies | 0.0100 | 0 | 0.636 | 0 | 1.00 | |

### 2026-12-29: values to beat

`benchmarks/organoid/score.py`, high contrast, mean over the three poses with the largest minus the smallest in brackets:

| Phantom | Volume | S1 | C | NCC | NCC inside | Mass ratio |
|---|---|---|---|---|---|---|
| MLO | **878 nm, to beat** | 0.0155 (0.0001) | 0.0085 (0.0001) | 0.413 (0.003) | 0.398 | 0.60 |
| MLO | 632 nm | 0.0211 | 0.0031 | 0.290 | 0.255 | 0.24 |
| MLO | third instrument | 0.0245 | 0.0007 | 0.251 | 0.243 | 0.06 |
| MLO | blank shape | 0.0125 | 0 | 0.388 | 0 | 1.00 |
| MTLO | **878 nm, to beat** | 0.0088 (0.0000) | 0.0311 (0.0000) | 0.793 (0.000) | 0.746 | 0.92 |
| MTLO | 632 nm | 0.0174 | 0.0148 | 0.642 | 0.580 | 0.51 |
| MTLO | third instrument | 0.0302 | 0.0014 | 0.296 | 0.255 | 0.06 |
| MTLO | blank shape | 0.0100 | 0 | 0.636 | 0 | 1.00 |

S1 of the 878 nm volumes for the changed designs lies between 0.0147 and 0.0168 for MLO and between 0.0084 and 0.0101 for MTLO.

The published volume of MTLO is close to the design. That of MLO is not: its lower part is mostly noise, and the blank shape has a better S1 (0.0125 against 0.0155), so a better S1 than the published volume of MLO proves little by itself. Its fitted length along the axis is 21 to 22 % below the design, against 10 % for MTLO. Part of that may be the fit following the noise and not the printed object, and our volumes are scored in the same poses.

### 2026-12-29: holograms to fields

`benchmarks/organoid/fields.py`, before any reconstruction:

- Fields of 512 × 512 pixels of 0.3025 µm, field with the object over field without it. All 180 directions of both phantoms lie on a circle of 167.9 bins, spread 0.9 bins or less.
- The beam does not reach the corners of the image. Where the amplitude of the reference is below a tenth of its 90th percentile, the ratio is set to 1; the limit was chosen from the noise of six views, which rises steeply below it. 88 % of the pixels stay, and only they count for the held-out error.
- Amplitude 1 and phase 0 are taken from the lit border of each view.
- Check on a computed shell of 90 µm with the same index steps, six views, beam propagation, holograms with photon noise and 8-bit rounding: the ratio returns within 1.5 % of its scattered part, the directions within 0.01 bins.
- In some views of MLO the object or its diffracted light reaches the edge of the lit field, so those views are incomplete. MTLO lies inside it in the views looked at.

### 2026-12-29: candidate settings, listed before the first reconstruction

The same for both phantoms. Grid 512 × 512 × 400 voxels of 0.3025 µm. Where the beam does not reach, the field ratio is 1 and is used as it stands; the held-out error counts the lit pixels only.

First order: phase unwrapped by QoraHolo, amplitudes below 0.05 set to 0.05 before the logarithm. No solver; Gerchberg-Papoulis with 5, 10, 20 or 40 iterations; FISTA-TV with 20 iterations and a weight of 0.003, 0.01, 0.03 or 0.1. The best of each solver is run on all views and scored for the record.

Multi-slice: start from the first-order setting with the lowest held-out error, run without the held-out views. All views in every step, with momentum, the automatic step and the obliquity weight; the index is not allowed below that of the oil. TV weight 0, 0.01, 0.03, 0.1 or 0.3 with 10 iterations, then the two best weights with 30. The best of these seven is run on all views and scored once.

### 2026-12-29: tilt between the exposures, and views that are cut off

Written after a first-order run for MTLO and MLO on fields without the first correction. That run is discarded; of its results only held-out errors were seen, no score against the design. The candidate settings stay as listed.

- **The beam turns by a fraction of a bin between the exposures with and without the object.** In about half of the views of MTLO this left a phase slope of 0.5 rad and more beside the object. The slope is now fitted there, taken out and added to the direction of the illumination. The computed check has such a turn too: the ratio returns within 2.5 % of its scattered part, the directions within 0.01 bins.
- **Rule for a view that is cut off:** on the rim of the lit area, 4 to 15 pixels wide, the field ratio smoothed over 3 pixels differs from 1 by more than 0.75 on more than 5 % of the pixels. The rule reads the fields only. It marks no view of MTLO.
- MLO is scored twice, with all views and without the views the rule marks. The setting is the one chosen with all views; it is not chosen again. The rule for a win applies to the run with all views, the other is shown beside it.

### 2026-12-29: how our volumes are tied to the published one

Written before any volume of ours was scored. A volume of ours is turned and mirrored in the 16 possible ways about and along the optical axis, the best is found by the NCC with the published 878 nm volume, and nine parameters are then fitted as for the poses. The fit reads the published volume only. Check: the published volumes, resampled to our grid with a known pose, noise, a quarter turn and a flip, come back with a median error of 0.09 µm for a point, at most 0.23 µm.

The rule marks 97 of the 180 views of MLO as cut off: 1 to 42, 44, 46 to 64 and 146 to 180. The first-order volumes of MLO describe the held-out views worse than an empty volume does (1.40 against 1); the multi-slice run starts from the best of them all the same, as listed.

### 2026-12-29: first scoring of our volumes, and a fault in the tie

Our volumes were scored once and **won on neither phantom**. The tie of our volumes to the published one was wrong in that scoring:

- It tried quarter turns and allowed 10° around them. All three volumes of MTLO stopped at the 10° limit.
- The volumes of MLO came out in different orientations, two of them upside down against the other two, with an NCC of 0.42 to 0.48.
- The check of the tie had used a turn of 1.5° and could not show this.

| First scoring, faulty tie | S1 | C | NCC | NCC of the tie |
|---|---|---|---|---|
| MLO, published 878 nm | 0.0155 | 0.0085 | 0.413 | |
| MLO, multi-slice | 0.0190 | 0.0005 | 0.081 | 0.479 |
| MLO, multi-slice without the cut-off views | 0.0200 | 0.0000 | 0.053 | 0.418 |
| MLO, Rytov with Gerchberg-Papoulis | 0.0190 | -0.0009 | 0.028 | 0.483 |
| MLO, Rytov with TV | 0.0199 | -0.0007 | 0.030 | 0.433 |
| MTLO, published 878 nm | 0.0088 | 0.0311 | 0.793 | |
| MTLO, multi-slice | 0.0123 | 0.0280 | 0.644 | 0.900 |
| MTLO, Rytov with Gerchberg-Papoulis | 0.0125 | 0.0286 | 0.634 | 0.910 |
| MTLO, Rytov with TV | 0.0123 | 0.0292 | 0.650 | 0.909 |

Only the tie is changed, **after these scores were seen**: every turn about the optical axis in steps of 10° is tried, with and without a flip and a mirror, and the turn is then free. It still reads the published volume and not the design. Checked before the second scoring on both published volumes with turns of 27° and -64° besides the flip and quarter turn: median error of a point 0.04 µm, at most 0.11 µm. Volumes, settings, poses, regions and the rule for a win are the same. The volumes are scored a second time with it, and both scorings are reported.

### 2026-12-29: step 5, first change: the start of the multi-slice run

**After a first attempt that did not win.** The reason is written in the [results](organoid-results.md): the phase of MLO cannot be unwrapped reliably, its first-order volume is a poor start, and the multi-slice run from it did not converge. Results of this step do not change the result of the benchmark and are marked as later ones.

Only the start is changed. TV weight, iterations, views and the held-out views are those of the kept multi-slice setting of each phantom, and both phantoms go through the same procedure. Starts, listed before the run:

- oil everywhere, which needs no unwrapped phase;
- the index step of the first start, halved;
- the first start blurred with a Gaussian of 1 µm;
- the same with 3 µm.

The start with the lowest held-out error is kept if it is lower than that of the first start (0.875 for MLO, 0.282 for MTLO); otherwise the change is dropped for that phantom. A kept volume is run on all views and scored once with the regions, poses, tie and rule of the second scoring.

### 2026-12-29: result of the first change, and the second: more iterations

**After a first attempt that did not win.** Held-out errors of the starts, 30 iterations each:

| Start | MLO | MTLO |
|---|---:|---:|
| first start | 0.875 | 0.2823 |
| oil | 0.824 | 0.848 |
| halved | 0.814 | 0.564 |
| blurred by 1 µm | 0.810 | **0.2818** |
| blurred by 3 µm | **0.790** | 0.2822 |

The kept volumes, scored once: MLO 0.0189 / 0.0021 / 0.149 (S1, lumen contrast, NCC), behind the published volume and on every measure slightly worse than with the first start, although its held-out error is lower; MTLO 0.0081 / 0.0349 / 0.836, as before.

Second change, listed before the run: 100 or 300 iterations in place of 30, with the starts kept above and all else the same, for both phantoms. This is **outside the settings listed for the rule** and cannot change the result of the benchmark. The number with the lowest held-out error is kept if it is lower than with 30 iterations, run on all views and scored once. If MLO levels off far above the error of MTLO, it is stuck and not merely slow, and more iterations are not tried.

### 2026-12-29: result of the second change

**After a first attempt that did not win, and outside the settings listed for the rule.** The benchmark stays not won, whatever these numbers say. Held-out errors:

| Iterations | MLO, start blurred by 3 µm | MTLO, start blurred by 1 µm |
|---|---:|---:|
| 30 | 0.790 | 0.2818 |
| 100 | 0.661 | 0.2753 |
| 300 | **0.590** | **0.2751** |

300 iterations were kept for both, run on all views and scored once with the regions, poses, tie and rule of the second scoring:

| 878 nm, mean over three poses | S1, index RMSE | lumen contrast | NCC | NCC inside | mass ratio | NCC of the tie |
|---|---:|---:|---:|---:|---:|---:|
| MTLO, published | 0.0088 | 0.0311 | 0.793 | 0.746 | 0.92 | |
| MTLO, 30 iterations, first start | 0.0081 | 0.0349 | 0.835 | 0.794 | 0.97 | |
| MTLO, 300 iterations | 0.0069 | 0.0357 | 0.885 | 0.850 | 0.95 | 0.970 |
| MTLO, blank shape | 0.0100 | 0 | 0.636 | 0 | 1.00 | |
| MLO, published | 0.0155 | 0.0085 | 0.413 | 0.398 | 0.60 | |
| MLO, 30 iterations, first start | 0.0187 | 0.0027 | 0.187 | 0.148 | 0.45 | |
| MLO, 300 iterations | 0.0182 | 0.0081 | 0.284 | 0.271 | 0.57 | 0.534 |
| MLO, blank shape | 0.0125 | 0 | 0.388 | 0 | 1.00 | |

- MTLO is ahead of the published volume in every pose and for every changed design, by more than with 30 iterations. It is one phantom, printed and measured once by one group, and this setting was chosen after the scores of the first ones were known. Its lumen contrast is 3 % above that of the design (0.0347).
- MLO is behind on all three measures in every pose, the lumen contrast by 0.0003 to 0.0005. The blank shape beats it on S1 and NCC. Its tie to the published volume is weak, so its scores are less certain than those of MTLO.
- The held-out error of MLO fell again from 100 to 300 iterations, and its fit to the holograms still improved by 0.07 % an iteration at the end, but 0.590 is twice the error of MTLO. By the rule written above it counts as stuck, and more iterations are not tried. What holds it back is not shown; the unreliable phase of its fields and the 97 cut-off views remain the candidates.
