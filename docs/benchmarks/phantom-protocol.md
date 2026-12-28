# Measured phantom benchmark: protocol

Written before any reconstruction of these data with QoraHolo and before the published reconstructions were opened. Later changes go under [Amendments](#amendments) with their reason; the text above them stays.

## Data

[Zenodo 7233563](https://zenodo.org/records/7233563), CC BY 4.0, described in [Krauze et al. 2022](https://arxiv.org/abs/2208.09311): a 3D-printed phantom, a cell-like target inside a 60 × 60 × 40 µm block of random rods, measured with an off-axis holographic tomograph at 633 nm and 835 nm (180 illuminations on a cone of 47°, detection NA 1.3, immersion oil n = 1.5123 at 632 nm). The record holds the amplitude and phase projections, the designed index volume and three published reconstructions per wavelength:

- GPSC: Gerchberg-Papoulis with a finite object support, first-order scattering;
- MSBP-E: multi-slice beam propagation fitted to the complex field;
- MSBP-I: multi-slice beam propagation fitted to the amplitude only.

The paper compares them by images and line profiles and gives no error number for them. Their scores below are therefore computed here from the published files, with the same code and rule as every other volume.

The authors describe the phantom as multiple scattering at 633 nm and weakly scattering at 835 nm. **633 nm decides the benchmark; 835 nm is reported beside it.**

## Known uncertainty of the truth

The design is what was sent to the printer, not a measurement of the print. The paper states an accuracy of the order of 100 nm for the geometry and 5 × 10⁻⁴ for the index, with a largest index difference of 0.03. The rods are 0.5 µm wide, so the geometry term matters. No score is quoted without the spread these two terms cause.

## Registration rule

One rule for every volume, published or new. It uses the normalised cross-correlation (NCC) of the index with the design, which does not change when the index is offset or scaled, so it cannot reward a volume for its index values.

1. Axis order and direction: of the 16 arrangements that keep z as the optical axis (transpose, three flips), the one with the highest NCC between the design and the mean of the three published volumes of that wavelength.
2. Pose: three shifts, three rotations and one scale per axis (within ±3 %) that maximise the same NCC. The published volumes alone fix the pose, once per wavelength; a new reconstruction never moves it.
3. Each volume then gets its own shift, at most 1 µm per axis, by its own NCC. Nothing else is fitted per volume.

The main score is also given with the scales fixed to 1.

## Scores

Volumes are interpolated linearly onto the design in one common grid of 0.1 µm. The region is the scattering block plus 2 µm on each side, cut to what all volumes of that wavelength cover.

| | Score | Definition |
|---|---|---|
| S1 | **index RMSE (main)** | root mean square of n − n_design over the region |
| S2 | skill | 1 − (S1 / S1 of a volume that is immersion oil everywhere)²; 0 means no better than an empty volume |
| S3 | reachable RMSE | S1 with n − n_design first cut to the spatial frequencies this geometry measures |
| S4 | mass ratio | sum of (n − n_oil) over the region, divided by the same sum of the design |
| S5 | NCC | with the design, after registration |
| S6 | parts | S1 inside the cell target and in the rods, separately |
| S7 | time | seconds from projections to index, the GPU named, load time excluded |

S2 is there because the rods fill a quarter of the block with a small index step: an empty volume may already have a low RMSE.

## When a difference counts

The design is changed by its own uncertainty: every rod and wall 0.05 µm thicker and thinner on each side, the index step 5 × 10⁻⁴ higher and lower, and the volume shifted by 0.1 µm along each axis. Volume A is better than B only if its S1 is lower for the design and for every changed design.

## Choosing parameters

Regularisation weight, step and number of iterations are chosen without the design. Every tenth illumination (18 of 180) is held out; the setting with the smallest field residual on the held-out illuminations is used, and the final run uses all 180. The candidate settings are listed before the run. If a score is also shown for settings picked with the design, it is labelled "tuned on the truth" and is not used for any claim.

## Order

1. Check the reading of the files against numbers the paper prints: 180 projections, 47°, NA 1.3, largest index step 0.03, fill factor about 25 %, and the phase noise in an object-free region, 0.10 rad at 633 nm and 0.08 rad at 835 nm.
2. Score the three published volumes per wavelength.
3. First order: Rytov, with Gerchberg-Papoulis and with total variation, QoraHolo as it is.
4. Multi-slice beam propagation, QoraHolo as it is.
5. What the measured data turn out to need, one change at a time, each with its effect on the scores.

## Stop rule

If after step 4 the multi-slice volume at 633 nm is not better than the best published volume in the sense above, the result is written down with its cause and the benchmark stops there.

## Amendments

### 2026-12-29, before any score was computed

Made after reading the files and looking at the volumes. No reconstruction with QoraHolo exists yet and no error against the design has been calculated.

1. **The rods in the design file are not the rods that were printed.** Seen along the optical axis, the rods form a barcode in x and in y. Normalised cross-correlation of these barcodes, best over shift, scale, direction and mirror:

   | Compared | Long strips | Windows of 12 µm | Single layers (835 nm MSBP-I) |
   |---|---:|---:|---:|
   | measured volume with measured volume | 0.72 to 0.95 (15 pairs, also across wavelengths) | 0.81 to 0.91 (3 pairs) | 0.69 to 0.92 |
   | design with measured volume | 0.34 to 0.44 | 0.48 to 0.50 | 0.50 to 0.63 |
   | random rods of the same kind with measured volume | mean 0.41, highest 0.48 | mean 0.48, highest 0.54 | mean 0.60, highest 0.68 |

   The design does no better than random rods. The short windows rule out the bending of the print as the reason. The paper calls the rods pseudo-random; the file seems to hold another draw of them. **An index error over the whole block against this file has no meaning and is dropped.**

2. **The cell target is the printed one.** Fitted on the cell alone, its inner structure (nucleus, nucleoli, line target, index gradient) selects the same mirror case in all three volumes at 835 nm (NCC 0.55 to 0.63 against 0.42 to 0.57 for the other cases) and in GPSC and MSBP-E at 633 nm (0.54 and 0.55 against at most 0.44). The 633 nm MSBP-I volume was not fitted: the start point was wrong.

3. Changed scores. S1, S2, S3 and S5 are taken over the **cell target**, the region the paper also evaluates, grown by the 0.5 µm gap that the design keeps free of rods. The rods still do what they were printed for: the light has to cross them. S6 splits the cell into its body, its nucleus with nucleoli, and its line target. For the block, only quantities that do not depend on where a rod lies are kept: mass ratio (S4) and filled fraction. The rods are checked against the data instead, by the field residual on the held-out illuminations.

4. The stop rule applies to S1 over the cell at 633 nm.

5. The published files differ in axis order (GPSC against the other two) and in content (GPSC holds the index, the others the step from the oil). Each file gets its own arrangement of axes. All scores use the index **step** from the immersion oil, because the oil index is 1.5068 at 835 nm and 1.5123 at 633 nm while the design is given for one wavelength only. The dispersion of the resin is not known and is stated beside the 835 nm scores.

6. The print is smaller than the design: single fits of the cell give scales of 0.94 to 0.99 across and 0.89 to 0.95 along the axis for GPSC and MSBP-E. The limit of ±3 % is widened to ±12 %. The pose is fitted on the cell.

7. The files hold 172 projections at 633 nm and 171 at 835 nm, not 180; the last one is along the axis. Mean angles are 49.6° and 46.7° in place of 47°. Every tenth projection is held out as planned. The largest step of the design is 0.027 and its filled fraction 28 %, near the printed 0.03 and 25 %. The phase noise has not been checked yet: the corners of the projections are filled with zeros, and an object-free region has to be chosen.

### 2026-12-29, second amendment, before any score was computed

1. **Pose.** The files do not share an origin (MSBP-I lies about 3.3 µm away along the axis and 2 to 4 µm across), so step 2 of the registration rule cannot use their mean. For each wavelength the pose is fitted on the cell with the volume that matches it best, MSBP-E. Every other volume of that wavelength, published or new, is tied to MSBP-E through the rods, which are the same object seen in the same projections: shift, rotation and one scale per axis with the highest correlation of the band-passed volumes in the block. The design plays no part in the tie, and no volume gets a further fit of its own (step 3 is dropped). This favours MSBP-E, if anything.
2. The ties of the published volumes: GPSC 0.88 and MSBP-I 0.81 at 835 nm, 0.82 and 0.70 at 633 nm, with rotations of at most 0.2°.
3. The 633 nm GPSC file gives a voxel of 0.20057 µm, the same number as the 835 nm file. Its projections span 646 × 0.21873 µm = 141.30 µm, which over 678 voxels is 0.20840 µm. The tie finds the file's scale 3.9 % off in x and 3.8 % in y, against 3.8 % from this arithmetic. The scale of the tie corrects it.
4. The cell has the same size at both wavelengths within 1 to 3 %, but the rods around it are 5 % closer together in the 835 nm data. Either the lattice shrank between the measurements or two prints were measured; the paper does not say. The two wavelengths are therefore registered separately, and the shrinkage given above holds for the cell only.
5. Repeating the cell fit from three starts moves the pose by up to 0.1 µm, 1.0° and 1.5 %. The spread of each score over these three poses is quoted with it, next to the spread from the design's own uncertainty.

### 2026-12-29, third amendment, after scoring the published volumes and before any reconstruction with QoraHolo

Scores of the published volumes over the cell, S1 for the best of three fitted poses (they differ by less than 0.0001):

| | S1, 633 nm | S1, 835 nm | nucleus contrast, 633 nm | nucleus contrast, 835 nm |
|---|---:|---:|---:|---:|
| GPSC | 0.0106 | 0.0100 | 0.0010 | 0.0017 |
| MSBP-E | **0.0089** | **0.0086** | 0.0006 | 0.0012 |
| MSBP-I | 0.0151 | 0.0105 | -0.0012 | 0.0045 |
| design | 0 | 0 | 0.0101 | 0.0101 |
| cell shape with one index, no content | 0.0051 | 0.0051 | 0 | 0 |
| empty | 0.0235 | 0.0235 | 0 | 0 |

Nucleus contrast is the mean step of the body minus the mean step of the nucleus with its nucleoli.

**S1 alone can be won by smoothing.** A cell of the right shape without any content scores lower than all three published volumes. The condition for a win is therefore made stricter. At 633 nm a new volume is better than the published ones only if

1. its S1 is below 0.0089 for the design and below that of MSBP-E for every changed design, as before, and
2. its nucleus contrast is above that of every published volume at that wavelength, 0.0010, and
3. its NCC over the cell is above that of every published volume at that wavelength, 0.53.

The row "one index, no content" is shown in every table of results. A volume that passes 1 but not 2 or 3 is reported as smoother, not better.

### 2026-12-29, fourth amendment: the rule for a win, before any reconstruction with QoraHolo

**A volume wins if it beats the best published value at 633 nm on all three measures.**

| Measure | To beat | Where it comes from | Blank cell | Blank cell passes? |
|---|---:|---|---:|---|
| S1, index RMSE over the cell | below 0.0089 | MSBP-E, 633 nm | 0.0051 | yes |
| nucleus contrast | above 0.0010, towards 0.0101 of the design | GPSC, 633 nm | 0 | **no** |
| NCC over the cell and its 0.5 µm gap | above 0.533 | MSBP-E, 633 nm | 0.865 | yes |

The three values come from two different volumes; no published volume holds all of them. They are compared unrounded, and S1 also has to stay below that of MSBP-E for every changed design.

The blank cell has the shape of the design and one index inside, its mean. It passes two of the three measures by its outline alone, so the nucleus contrast is the only one that asks for content. For that reason a fourth number is reported beside them, not as a condition: the NCC inside the cell, where the blank cell has 0. The published volumes at 633 nm have 0.12 (GPSC), 0.19 (MSBP-E) and 0.13 (MSBP-I).

Blurring does not produce a win. With a Gaussian of 0.3, 0.6, 1.0 or 1.5 µm no published volume at 633 nm passes all three: S1 of MSBP-E falls to 0.0085, but its nucleus contrast falls from 0.0007 to 0.0004 and then below zero.

Every volume made with QoraHolo is reported with the same four numbers and the blank cell beside it, whether it wins or not.

### 2026-12-29, candidate settings for the first-order runs, listed before the first run

Grid: the pixel of the projections in all three directions, depth 56 µm. Amplitudes below 0.05, which the files contain down to negative values, are set to 0.05 before the logarithm.

- Phase: as stored in the file, or unwrapped again by QoraHolo.
- Solver: none; Gerchberg-Papoulis with 5, 10, 20 or 40 iterations; FISTA-TV with 20 iterations and a weight of 0.003, 0.01, 0.03 or 0.1.

That is 18 settings per wavelength. Each is run without the held-out projections and compared by the relative field error of the held-out projections, computed from the volume by beam propagation inside the measured aperture. The best Gerchberg-Papoulis and the best TV setting are then run on all projections and scored.

### 2026-12-29, candidate settings for the multi-slice runs, listed before the first run and before any first-order result was seen

Same grid and depth as the first-order runs. Outside the measured aperture the files hold phase 0 and amplitude 1, a field ratio of 1, and it is used as it stands.

- Start: the first-order setting with the lowest held-out residual, of either solver, run again without the held-out projections.
- All projections in every step, with momentum, the automatic step and the obliquity weight; the index is not allowed below that of the oil.
- TV weight 0, 0.01, 0.03, 0.1 or 0.3 with 10 iterations, then the two best weights with 30.

That is seven settings per wavelength, compared by the same held-out residual. The best one is run on all projections and scored with the four numbers of the rule above, once. If it does not win, no further setting is tried on this rule; the reason is written down instead.

Both runners were tried on a simulated sphere with a denser core (64 × 64 × 48 voxels, 30 projections at 47°, phase noise 0.02 rad, noise-free amplitude): index RMSE 0.00101 with Gerchberg-Papoulis, 0.00080 with TV and 0.00051 with the multi-slice model, against 0.00371 for an empty volume. The simulation uses the same propagation model as the solver, so this checks the runners, not the model.

### 2026-12-29, additions after the runs

Neither changes a score, a setting or the rule for a win.

1. After the multi-slice volume at 633 nm had been scored, a check was added: the nucleus contrast with the mask turned and mirrored to wrong places in the cell. It is reported with the results as a limit of the win.
2. The scoring code was put into the repository as `benchmarks/phantom/score.py`, with the fitted poses in `poses.json`.
