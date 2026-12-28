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

None.
