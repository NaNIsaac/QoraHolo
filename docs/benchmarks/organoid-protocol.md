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
