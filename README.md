# roman-slitless

Point-source (supernova) spectra from Roman WFI prism and grism exposures, read straight from MAST.

The package needs no full-file downloads. L2 `_cal.asdf` and L1 `_uncal.asdf` arrays are stored in
4 MiB LZ4 chunks, so a cutout fetches the YAML tree, the block index and the chunks holding its rows
through ranged GETs on MAST's pre-signed S3 URLs. A 1200-row full-width L2 cutout reads about 40 MB
of a 207 MB file, in about 15 s.

## Install

The package needs Python 3.11 or later and a Rust toolchain (cargo/rustc, e.g. from
[rustup.rs](https://rustup.rs/)) to compile the Rust numerical core when installing from source.
The `python3` that ships with macOS is older, so make an environment first, with conda or with a
Python from python.org or Homebrew. With pip:

```bash
conda create -n roman-slitless python=3.12    # or: python3.12 -m venv roman-slitless-env
conda activate roman-slitless                 # or: source roman-slitless-env/bin/activate
pip install "roman-slitless[roman,plot] @ git+https://github.com/skyportal/roman-slitless"
```

To update an existing install, replace the package. A plain `pip install` or `pip install -U`
keeps the installed copy whenever the version number is the same:

```bash
pip install --force-reinstall --no-deps "roman-slitless[roman,plot] @ git+https://github.com/skyportal/roman-slitless"
```

To work on the code, clone it and install it editable:

```bash
git clone https://github.com/skyportal/roman-slitless
cd roman-slitless
pip install -e ".[roman,plot]" pytest
pytest
```

The `roman` extra (roman_datamodels, gwcs) is needed to read L2 WCS. `siaf` (pysiaf) places
targets on L1 exposures, which carry no WCS. The examples below use
[uv](https://docs.astral.sh/uv/), which keeps its own environment for the clone:
`uv sync --extra roman --extra plot` installs it, and `uv run <command>` runs a command in it.
With pip, drop the `uv run` prefix. The same code is also published as a container image,
`ghcr.io/skyportal/roman-slitless:latest`.

## Use

```bash
uv run roman-slitless find 243.8978 57.7320
uv run roman-slitless extract 243.8978 57.7320 --elements PRISM -o out/2026wpy --plot
uv run roman-slitless extract 243.8978 57.7320 --elements GRISM -o out/2026wpy-grism
uv run roman-slitless payload out/2026wpy/prism_combined.csv out/2026wpy/summary.json --obj-id 2026wpy --instrument-id 1201
```

`extract` writes per-exposure row tables (`frames/<obs_id>.csv`), a combined spectrum per element
(`<element>_combined.csv`, 25 nm bins) and `summary.json` (geometry, flux tie and trace
diagnostics per exposure). `payload` prints a SkyPortal `POST /api/spectra` body in Å and
erg s⁻¹ cm⁻² Å⁻¹.

From Python:

```python
from roman_slitless import reduce_target

res = reduce_target(243.8978, 57.7320, elements=["PRISM"])
res.combined["PRISM"]      # wavelength_nm, flam, flam_err (W m^-2 nm^-1), nframes
res.frames[0].meta         # per-exposure diagnostics
res.failed                 # obs_id -> why that exposure gave no spectrum
```

`reduce_target` reads every exposure covering the target from MAST's S3 bucket, 10-30 s each
and four at a time on a fast connection, then queries Gaia and 2MASS; a target with 14 prism
exposures takes about 2 minutes, longer on a slower connection. It reports each step and each
exposure's outcome on stderr as it goes; `verbose=False` turns that off, and a program that
configures `logging` itself gets the same messages from the `roman_slitless` logger. An exposure
that gives no spectrum is left out of the combined one, and `res.failed` says why.

MAST's search can miss public exposures: in December 2026 it listed none of program 1084's prism
data. `obs_ids=["r0108414002001001004_0002_wfi07_prism", ...]` (`--obs-id`) reads exposures by name,
listed or not, and only those.

### Which source made a zeroth order

A bright source leaves a compact zeroth order on grism exposures, about 1500 rows below its own
position, where it can pass for an emission line in another source's spectrum. From the pixel of
such a spot, `zeroth` gives the sky position of its source and the Gaia stars within 5″ of it:

```bash
uv run roman-slitless zeroth r0108801001001011001_0007_wfi06_grism 3559 2575
```

```python
from roman_slitless import zeroth_order_sky

ra, dec = zeroth_order_sky("r0108801001001011001_0007_wfi06_grism", 3559, 2575)
```

x and y are 0-based pixels of the whole detector, as in the L2 `data` array (DS9 counts from 1).
In `res.frames[i].rows`, `row` is y and `xc` is x. On 14 exposures of programs 1088 and 1033, all 97
zeroth orders measured came back to the right Gaia star, 0.5″ to 2.5″ away; the offset is the
exposure's pointing error and is the same for all its stars to 0.15″. The prism has no zeroth order.

## Method

For each exposure:

1. **Trace geometry from field stars.** Gaia DR3 stars on the same cutout are traced (from the
   ESA archive, or IRSA's copy when ESA does not answer with a table). The trace x offset, tilt
   and half-plateau blue and red edge rows are fitted as planes in detector (x, y). The planes
   are measured relative to the WCS positions, so a WCS offset common to the frame cancels. A
   frame whose stars show a second image across the dispersion (a pointing jump during the
   exposure) or blurred traces is refused here; `reject_doubled=False` (`--keep-doubled`)
   extracts it anyway.
   Traces are first placed from the exposure pointing with the SSC optical models (see
   [GDPS trace model](#gdps-trace-model) and [Prism trace model](#prism-trace-model)), and the
   stars are searched within ±20 px of that and over its predicted edges ±60 rows. The planes
   then fit measured minus predicted. `gdps=False` (`--no-gdps`) searches the wide window about
   the WCS positions.
2. **Cross-dispersion profile.** The de-tilted profiles of the brightest isolated stars are
   stacked in five bands along the trace. Each is normalised to unit sum over ±6 px, the box that
   defines stellar trace fluxes.
3. **Per-row extraction.** Each row of the target's trace is fitted, weighted by ERR, with that
   profile, optionally a host profile, and a linear background. Flagged bad pixels are left out,
   and a row missing a pixel within 2.5 px of the trace centre is dropped. The trace centre is
   refined from the target's own trace when at least three 15-row bands detect it. A refinement
   that runs to the ±2 px limit has locked onto a host or neighbour, so it is ignored.
4. **Wavelengths.** The CRDS absflux table is mapped onto rows between the target's own
   half-plateau edges when it is bright enough. Otherwise the edges come from the star planes, and
   the grism stretch from the CRDS optical model when star blue edges are scarce. Grism
   wavelengths come from the GDPS dispersion instead (see [Wavelengths from GDPS](#wavelengths-from-gdps)),
   unless `--no-gdps` is given or the frame falls back to the wide search. Prism wavelengths
   come from the edges on either route. The grism red edge is placed at each detector's own
   table cutoff (`calib.edge_indices`).
5. **Flux.** Per-row counts are divided by the CRDS sensitivity per row. A 2MASS tie then
   compares synthetic J and H of 2MASS stars' traces in the same frame with their catalogue
   magnitudes, applied as a factor linear in wavelength. Raw CRDS fluxes are 0.4–0.7 mag faint.
   Frames with no usable 2MASS star take the typical offsets in `calib.DEFAULT_TIE`.
6. **Host.** Up to four Roman direct images of the position are resampled onto the slitless grid and
   summed along detector y, with the target's own light (3 px) replaced by its surroundings. The
   median is the host's cross-dispersion profile. When no band of rows detects the target's own
   trace, host and target together place it, up to 1.5 px from the prediction. Positions without
   a Roman image use the Legacy Surveys DR9 z-band cutout (`host="legacy"` always does). Its
   resolution is about 10 Roman pixels, so a sharp host or neighbour within that distance makes
   the target's spectrum negative.
7. **Detection.** The same fit is repeated with a second source at 16 positions 4–11 px beside the
   target, where it should find nothing. `trace_snr` over the rms of those S/N values is
   `detection`; `TargetResult.detection` combines a visit's frames. Below 5 the spectrum may be host
   residuals and a warning says so: on 12 supernovae, four of the nine visits at 3–5 came out 1.8
   to 3.5 times brighter than imaging in at least one band.

## GDPS trace model

The L2 grism WCS can put a star's trace 70–280 px from where it lands, depending on the detector,
so the wide search spans ±260 px in x and −640..+530 rows. The SSC GDPS optical model
([RomanSpaceTelescope/GDPS_optical_model](https://github.com/RomanSpaceTelescope/GDPS_optical_model),
MIT, configuration `roman_wfi_grism_optmodel_20261214.yaml` shipped in `roman_slitless/data`)
predicts it from the pointing instead. `gdps.py` evaluates the model the same way the upstream
package does (to < 0.001 px), with WFI_CEN computed from the V1 keywords unless the target
aperture is WFI_CEN. Cal 1.0.x files take velocity-aberration scale 1.

Measured minus GDPS on isolated stars:

| Exposure | Trace x | Blue edge | Red edge |
|---|---|---|---|
| 1014 `r0101401001001011001_0001` (cal 1.2.0), 18 detectors, 5–17 stars each | +0.9 to +2.1 px per detector median; +4.5 for stars at x 520–820 on WFI11 | −0.5 to −4.4 rows | −0.1 to −13 rows (worst on WFI07, WFI16–18) |
| 2026wpy grism 149 s, WFI04 (cal 1.0.2, BORESIGHT) | +9.5 px | −14 rows | −16 rows |
| 2026zjg grism 149 s, WFI17 (cal 1.0.2, BORESIGHT), plane offsets | −4.0 px | −11 rows | −24 rows |
| 2026aaqg grism 6 × 98 s, WFI11/12 (cal 1.2.0, WFI_CEN), plane offsets | +0.6 to +1.8 px | −1.2 to +2.5 rows | −14 to +10 rows |

The red edges in this table are measured against a fixed table index of 846.5 (1917.7 nm). Against
each detector's own cutoff, the 1042 per-detector medians (cal 1.2.0, WFI_CEN) run from −5.4 to
+1.2 rows (median −0.4), and 1014 gives −1.3, +0.5, −2.4 and −2.2 rows on WFI11, WFI15, WFI16 and WFI17.

Against the wide search (`--no-gdps`), the GDPS route gives J 21.18, H 21.76 for 2026wpy (J 21.20,
H 21.74), J 19.37, H 19.25 for 2026zjg without a host model (19.37, 19.25), and 2026aaqg H within
0.05 mag frame by frame. The doubled frames among these are still refused.
`trace_model` in each frame's summary says which route placed it. If the GDPS-seeded search finds fewer
than three isolated stars, or the cutout has no WCS or pointing keywords, the frame falls back to
the wide search. Prism frames take the same route with the model in [Prism trace model](#prism-trace-model).

### Wavelengths from GDPS

Star edges show where the throughput ends, which is not a fixed wavelength. The CRDS grism table
cuts off at index 846.5 (1917.7 nm) on WFI01 and WFI10 but at 835.6 (1906 nm) on WFI16–18, and
1042 star edges follow it. Mapping every detector's red edge to 846.5 stretched the edge-based
wavelengths of 2026zjg (WFI17) by 1.1%, which put them 11 nm red at 1.8 µm.

`gdps.wavelength_solution` maps rows to wavelength along the GDPS trace of the target, which
matches DESI emission lines in program 1042 to 0.3 nm, and the 2MASS tie stars get the same
treatment. The star planes still set the trace position, tilt and extraction window.
Cal 1.2 pointings use the model's rows as they are. Cal 1.0.x pointings put traces 15–20 rows off
along the dispersion, so those rows are shifted by the star planes' red-edge offset from the table
cutoff (`wavelength_dy` in the frame summary).

Edge-based minus GDPS wavelengths at the target, in nm at 1.1 / 1.4 / 1.8 µm. GDPS is placed from
the pointing for 2026aaqg, and shifted by the red-edge offset for the cal 1.0.2 frames:

| Frame | Edges, fixed red index | Edges, per-detector red index (`--no-gdps`) |
|---|---|---|
| 2026wpy WFI04 (`…085001002001`) | −4.2 / −1.6 / +2.0 | −4.5 / −2.9 / −0.8 |
| 2026zjg WFI17 (`…086001002001`) | +3.8 / +7.0 / +11.2 | +2.5 / +1.7 / +0.8 |
| 2026aaqg WFI11, 4 frames | +4.5..+5.2 / +2.5..+6.1 / 0.0..+7.2 | +4.4..+5.1 / +2.1..+5.6 / −0.9..+6.4 |
| 2026aaqg WFI12, 2 frames (target's own edges) | −9.1..−7.0 / −3.4..+4.9 / +4.5..+20.9 | −9.6..−7.5 / −5.4..+2.8 / +0.3..+16.6 |

On the same frames the GDPS wavelengths follow the model to 0.1 nm (knots every 20 table pixels;
a straight line between the edges would be off by up to 3 nm near detector corners). Edge-based
wavelengths take their stretch from the star planes or from the target's own edges, which leaves
the 2026aaqg scatter above.

### Prism trace model

GDPS has no prism model. `gdps.py` uses SSC's ground (TVAC) prism model,
`roman_wfi_prism_optmodel_ctx0001.yaml`, fetched from CRDS at run time like the other CRDS
references; the `optical-model-prism-v0.8` release of
[roman-grs-pit/roman_disperser_data](https://github.com/roman-grs-pit/roman_disperser_data)
(`Roman_prism_OpticalModel_v0.8.yaml`, used by roman_disperser since v0.14.0) holds the same
coefficients. It has the grism model's layout (`orders/1` with `xmap_ij_coeff`, `ymap_ij_coeff`,
`crv_ijk_coeff`, `ids_ijk_coeff`) and its dispersion polynomials run in log10(λ / 1.2 µm), so a
trace spans about 200 rows from 0.75 to 1.85 µm, at 2 nm per row at the blue end and 9 nm per row
at the red. Two in-flight terms place it on the sky:

- **Chip distortion.** The ground model has none, so it takes the in-flight grism model's, which
  places the detectors and applies to both elements. Within a detector it cuts the robust
  scatter of stars' edge rows about the prediction from a median of 2.3 rows (up to 5.9) to
  0.7-0.9 (up to 2.6).
- **Trace offset.** Ground traces land 27-47 px to the right of the stars' traces and 48-70
  rows below them, by amounts that vary smoothly across the focal plane. `gdps.TRACE_OFFSET`
  moves whole traces by a quadratic in field position, fitted to isolated Gaia stars on 26 cal
  1.2 frames: one 1089 exposure (WFI_CEN, all 18 detectors) and one 1042 exposure (WFI14_FULL,
  8 detectors).

Measured minus model on isolated stars, as plane offsets at the detector centre from the
package's own model-seeded search:

| Exposure | Trace x | Blue edge | Red edge |
|---|---|---|---|
| 1089 `r0108905039001002001_0001` (cal 1.2.0), 18 detectors, 55-84 stars each (fit) | −0.1 to +0.9 px | +0.1 to +1.6 rows | −1.3 to +0.2 rows |
| 1042 `r0104201001001014001_0001` (cal 1.2.0), 10 detectors, 14-24 stars each (8 in the fit) | −0.9 to −0.2 px | −1.8 to +0.6 rows | −1.4 to −0.2 rows |
| 1017 `r0101701001001004001_0001` (cal 1.2.0), 9 detectors, 24-38 stars each (held out) | −0.6 to +0.5 px | −0.8 to +0.6 rows | −2.2 to −0.8 rows |
| 1016 `r0101601001001002002_0001` (cal 1.2.0), 9 detectors, 3-15 stars each (held out) | −2.1 to −0.5 px | −1.8 to −0.6 rows | −3.5 to −1.5 rows |
| 2026wpy prism 149 s, WFI04 (cal 1.0.2, BORESIGHT) | +10.1 px | −15.7 rows | −16.0 rows |
| 2026zjg prism 149 s, WFI17 (cal 1.0.2, BORESIGHT) | −3.9 px | −22.2 rows | −23.8 rows |

The cal 1.0.2 offsets match the grism's on the same visits (+9.5 px, −14 and −16 rows; −4.0 px,
−11 and −24 rows), so they are pointing errors common to both elements, and the star planes
absorb them. The model-seeded search finds between 3 fewer and 5 more isolated stars than the
wide search on each frame. On the bottom row of the focal plane (WFI03, 06, 09, 12, 15, 18) prism traces end 150-176
rows below the WCS row, past the wide window's −125: there the wide search measures no red edges
(0 of 47-67 stars on the 1089 frames, 0 of 22-31 on 1017), and the model route measures them.

Prism wavelengths stay edge-based on both routes (`gdps.MODEL_WAVELENGTHS`), since the ground
model's traces run 0.3-2.4 rows (median 1.3) shorter edge to edge than the stars', about 1% in
scale. `gdps.wavelength_solution` handles the prism's dispersion all the same: knots every 20
table pixels follow it to 0.13 nm. With the wide search (`--no-gdps`) for comparison, the model
route gives J 21.04, H 21.37 for 2026wpy (J 21.01, H 21.40) and J 19.70, H 19.71 for 2026zjg
(19.71, 19.73), from the same edge rows and a trace x within 0.3 px. On 2026wpy the 2MASS tie
loses one of the wide route's four stars, whose trace sits 4 px off its plane prediction.
`tests/data/prism_1089_wfi15_star.fits.gz` (made by `tests/data/make_prism_fixture.py`) holds a
bottom-row star whose trace the model places to 0.8 px in x and 1.1 rows at the edges.

## Whole-field grism extraction

`roman_slitless.field` extracts every catalogued source in a program's grism frames and searches
the spectra for emission lines:

```bash
uv run roman-slitless field init 1042 fields/1042      # exposures.csv, catalog.csv, gaia.csv, desi.csv
uv run roman-slitless field init 1042 fields/1042 --catalog roman   # sources from 1042's own imaging instead
uv run roman-slitless field extract fields/1042         # frames/<obs_id>.npz, one per detector frame
uv run roman-slitless field combine fields/1042         # spectra.npz
uv run roman-slitless field lines fields/1042           # lines.csv, objects.csv
uv run roman-slitless field lines fields/1042 --null    # the same on negated spectra
uv run roman-slitless field dag fields/1042             # field.dag for the OSPool
```

- **Catalogue.** Read in 0.25° cells that touch any frame. Gaia DR3 stars fix each frame's x offset; DESI DR1 redshifts are for checks. `--catalog` picks the sources:
  - `legacy` (default): Legacy DR10 sources with z < 24.5 (`--mag-max`). They carry DR10 photo-z, or DR9's where DR10 has none.
  - `roman`: the program's own L2 imaging catalogues (`<obs_id>_cat.parquet` at MAST), each tied to Gaia, then merged over exposures and filters. A source must be detected in half the frames that cover it in its best band, and in 80% within 20″ × 10^(−0.2(G−12)) of a Gaia star brighter than G = 16, unless it is that star. Where only one frame covers a source (1014 has a single imaging exposure), one detection at S/N ≥ 10 is enough, though not near those stars. Magnitudes are medians of aperture totals (point-like) or Kron fluxes (extended) per band, cut at `--roman-mag-max` (25.5 AB at 1.4 µm). Size is the PSF-subtracted half-light radius. A source within 1.5 half-light radii of a brighter one is taken as a knot of it and dropped. Where Legacy covers the field, its photo-z are matched by position (0.5″), and a source Legacy calls a galaxy (by z − W1) is one here too; elsewhere single lines have no redshift support. Detections and per-frame Gaia ties are kept in `roman_detections.parquet` and `imaging.csv` and reused on reruns. On 1042 it lists four times as many sources as Legacy inside the Legacy footprint, so extraction costs about six times as much (3.5 min and 1.8 GB per frame).
  - `both`: the Legacy sources, with Roman magnitudes where matched, plus the Roman sources Legacy lacks (not within 1.5 half-light radii of a Legacy source).
- **Photometry model.** A source's AB magnitudes in every band it has (z, W1 and the Roman filters) are interpolated in log wavelength and held flat beyond the bluest and reddest.
- **Traces.** GDPS places every source's first- and zeroth-order traces from the pointing, with x corrected by a plane fitted to the Gaia stars. The 18 detectors of an exposure share its pointing error, so a frame with fewer than 10 isolated stars of its own, as in crowded fields, takes its offsets and the doubling test from the stars of its whole exposure: x from a plane across the focal plane, which follows a roll, and the edges as medians. With 1042's frames thinned to 6–8 stars each, this matches each frame's own full fit to 0.18 px in x and 2.1 rows at the red edge (0.23 px and 3.2 rows from the frame's own few stars). Rows keep GDPS's own wavelength scale, shifted 0.55 rows (`--row-shift`).
- **Contamination.** Bright zeroth orders are masked. Every source's first order is modelled from its own extraction, capped at 4× what its photometry predicts. Each source is then re-extracted with its neighbours subtracted, and pixels they dominate are masked. Bright light that no neighbour's model explains (bright-star halos, uncatalogued sources) and rows whose side bands disagree are dropped. A catalogued galaxy's modelled light does not mask its neighbours, which on 1042 gives 1.3% more spectra than a cut on the raw frame and 110 more objects with a line at S/N ≥ 7, against 18 more in the negated spectra. A crowded frame, where the median source's box holds more than 30 times its own light in neighbours' models after the first pass (1013: 0.3; 1042: 0.8 with Legacy sources, up to 9 with Roman's; 1047 in the LMC: 97–150), caps every model at the source's photometry, masks only where neighbours exceed 10σ, and runs five passes. With the usual settings the mask leaves almost nothing in such fields: on a 400-column strip of the densest 1047 frame the crowded settings give 1,755 spectra against 22, with 159 S/N ≥ 7 line objects against 34 in the negated spectra. The traces of stars below the catalogue limit still leave about 5σ of residual per pixel there, so expect a higher false-line rate than in galaxy fields.
- **Spectra.** f_λ on a 1 nm grid in 10⁻¹⁹ erg s⁻¹ cm⁻² Å⁻¹, from the GDPS in-flight sensitivity (`roman_wfi_grism_absflux_20261214.asdf`). Frames are inverse-variance combined, dropping single-frame outliers when there are three or more frames.
- **Lines.** A matched filter whose width follows the source size, applied after a 61 nm running-median continuum, finds the lines and gives their S/N. Fluxes come from Gaussians on a straight-line continuum, averaged over a grid of centres (±2 nm) and widths (0.8–10 nm) weighted by exp(−χ²/2): lines in the combined spectra are wider than the filter, from σ = 0.9 nm (1033) to 2.7 nm (1088) for compact emitters. The strongest line is tried as Hα, [OIII], [OII], Paβ, [SIII] and HeI. `z_conf` is `multi` when a second line matches, `photz` when a single line agrees with the photo-z, and `none` otherwise. An Hα call is refitted with [NII] λλ6548,6583 and [SII]: `l1_flux` is then the Hα+[NII] blend, which `ha_flux` and `nii_flux` split (the split is loose below S/N 10).
- **False positives.** `--null` runs the same search on the negated spectra, so any selection has a false-positive count.

Checks on program 1042 (4 × 298 s, 72 frames, 0.41 deg²):
- **Wavelengths.** DESI Hα+[NII] centroids come out at −0.2 nm with 1.2 nm scatter, and [OIII] at +0.2 nm. Correcting the rows with the stars' edge-row offsets makes them 3–5 nm worse.
- **Flux scale.** Synthetic J and H of 2MASS stars are 0.12 and 0.10 mag faint, which is the box's loss for a point source (`lines.APCOR`). Line fluxes include it, scaled for galaxies by the share of an exponential (de Vaucouleurs for DEV) profile of the catalogue's half-light radius inside the box (`lines.aperture_correction`, `apcor` in objects.csv). On Hα+[NII] injected into 1042 and 1088 spectra the fitted blend comes back within 3% from S/N 5 up, with 1.3–1.5× more scatter than its error; the matched filter's own amplitude holds 60–78% of Hα alone in 1088.
- **Purity.** At S/N ≥ 7, the negated spectra give 21% as many lines as the real ones.
- **Recovery.** 91% of DESI Hα lines with forced S/N of 7–20 are found. Hα identifications are 85% right.
- **Depth.** For a compact galaxy (r < 0.35″) with four exposures, the matched filter's 1σ line flux is 1.5 × 10⁻¹⁷ erg s⁻¹ cm⁻².
- **Roman catalogue.** Against a Legacy run measured the same way, `--catalog roman` finds 95% of the Legacy sources (86% at z = 24–24.5) and four times as many in all. DESI Hα+[NII] centroids scatter by 0.84 nm against 1.33 nm; the Gaia-tied near-infrared positions account for about half of the difference. It finds 402 Hα emitters at S/N ≥ 7 against 340, and the negated spectra give 17% as many against 11%. Most of the gain is multi-line redshifts of sources Legacy lacks, and the negated spectra match a third of those.

`field dag` writes `field.dag`, `extract.sub`, `reduce.sub` and `run.sh` into the field directory. Submit with `condor_submit_dag field.dag` from there.
- **Extraction jobs.** One per exposure: 18 detector frames read from MAST one at a time, using about 33 s and 2.5 GB each at 1042's density. At most `--max-jobs` run at once. An exposure with no catalogued source near any of its frames is refused without reading them, as are 1047's four LMC-bar exposures with the Legacy catalogue (DR10 has no sources there).
- **Reduce job.** It receives every frame (about 10 MB each), combines them and finds lines, so it suits fields of up to a few hundred exposures.
- **Container.** Jobs run in `/cvmfs/singularity.opensciencegrid.org/skyportal/roman-slitless:latest`.

Limits:
- **Grism only.** Field extraction uses GDPS's in-flight grism sensitivity and zeroth orders, which have no prism counterpart.
- **Outside Legacy.** `--catalog roman` needs imaging in the same program (1048 has none), and there it has no photo-z.
- **Large galaxies with `--catalog roman`.** The L2 catalogues split galaxies larger than about 2″ into knots and put their sizes at about half Legacy's, so on 1042 a third of them lose their spectra to neighbour masking. `--catalog both` keeps Legacy's sources there and loses 2%.
- **Calibration checked on 1042 alone.** The wavelength shift and the flux scale were measured only there, at cal 1.2.
- **High redshifts.** Single-line redshifts above z ≈ 1.3 have no photo-z support, because DR9 photo-z stops near 1.5.

## Checks against hand reductions

The hand reductions were done for the same exposures, and their spectra were posted to SkyPortal.

| Target | Data | Package | Hand reduction |
|---|---|---|---|
| SN 2026wpy (IIP) | prism 149 s, WFI04, live from MAST | J 21.01, H 21.40; bins within 3% | J 21.00, H 21.36 |
| SN 2026wpy | grism 149 s, WFI04 | J 21.18, H 21.76 (S/N 4 per 25 nm bin) | scaled to the prism |
| SN 2026zjg (Ia, bright host) | prism 149 s, WFI17 | J 19.71, H 19.73 (LS host) | J 19.84 with a 2-D host model; 19.37 without |
| SN 2026aaqg (Ia, J 21.8 on a bright host) | grism 6 × 98 s, WFI11/12 | not reproduced | J 21.83 ± 0.09 |

The 2MASS ties agree with the hand values: prism dJ 0.62, dH 0.70; grism dJ 0.58–0.66.

The two prism hand reductions are the spectra behind TNS reports:

| Target | TNS | SkyPortal (Orcus) | Report |
|---|---|---|---|
| SN 2026wpy | [2026wpy](https://www.wis-tns.org/object/2026wpy) | [2026wpy](https://orcusgate.org/source/2026wpy) | Classification SN II, z ≈ 0.07, from `r0102206124001002001_0001_wfi04_prism` (2026-12-11). As of 2026-12-11 this was the only TNS classification with instrument Roman-WFI. |
| SN 2026zjg | [2026zjg](https://www.wis-tns.org/object/2026zjg) | [2026zjg](https://orcusgate.org/source/2026zjg) | SN Ia at ~+30 d, z = 0.07, from `r0102206123001002001_0001_wfi17_prism` (best CSP-II match LSQ12gdj +33 d) |

The hand reduction (box extraction, trace offsets set by hand, GROUND absflux) ties the flux to the same-visit Roman imaging instead of 2MASS:
- It compares synthetic photometry with each filter's image in the same strip.
- Prism/imaging for 2026wpy is 0.59–0.71 (F087–F158).
- On ~100 bright isolated stars on WFI14 it is 0.72 (F087) and 0.60 (F158) once the box is wide enough.
- So raw CRDS fluxes come out 0.35–0.55 mag faint, close to the 2MASS ties above, with no extra loss at the blue end.

## Limitations

- **Targets fainter than their host.** The trace centre then has to come from imaging, because
  the fit follows the host. A Roman host profile supplies it; with `host="legacy"`, pass
  `trace_shift` (px) or a position measured on Roman imaging.
  SN 2026aaqg needed a per-frame SN offset measured on F146, plus the profile of a star 7″ away.
  With one offset for all six frames the red half of its spectrum is lost.
- **Host profiles are one-dimensional and grey.** The z-band profile does not change with
  wavelength. For SN 2026zjg the SN fluxes come out 0.15 (J) to 0.4 (H) mag brighter than with a
  2-D host model.
- **Doubled frames.** A pointing jump during the exposure repeats every source. `geometry.doubling`
  takes each uncrowded star's profile across its trace and finds its highest point 3-21 px out.
  The frame is refused when the median over stars exceeds 0.2 of the peak (clean frames: 0.05-0.13).
  On the 17 2026aaqg, 2026zjg and 2026wpy frames this refuses all seven known doubled frames,
  four with second images 3-6 px out at 31-89% of the first and three where no star trace is
  found, and extracts all ten clean ones. On synthetic frames it catches copies 3-20 px across
  the dispersion at 40% or more of the first image. It misses a copy along the dispersion (1.18
  times the flux for an equal copy), one more than 21 px across (half the flux for an equal copy,
  which the 2MASS tie should absorb since the stars are halved too; not checked) and one below about 20% of the first (fluxes within 12%).
- **Blurred frames.** The same test refuses a frame whose traces are wide, and the message says so.
  Frames count as doubled when most stars show a second peak of their own, and as blurred
  otherwise. Of 13 refused grism frames from programs 1022, 1033, 1048 and 1088, three are doubled
  and ten blurred (0.20-0.38 of the peak); four more show no measurable star trace in their
  central 2,000 rows.
  The 601 s prism frames of program 1028 on WFI09 at MJD 61349 have star profiles about 5 px wide
  across the dispersion (clean frames: 2 px), 35% of the peak 3 px out. Extracted with
  `reject_doubled=False`, three stars on one of them come out 3-15% brighter than on a clean
  frame. On another, where only three stars place the traces, two of three bright stars come out
  with no flux, so check each frame's `detection` before using the combined spectrum.
- **Neighbours along the dispersion.** Light from another source's trace that lands on the target's
  own trace counts as the target's, and `detection` does not see it. For 2026amvp the grism gives
  5–13 µJy at 1.0–1.4 µm (`detection` 8.4) where an image a day earlier has 0.1 µJy and the prism
  nothing. Compare a spectrum with imaging or with the other element before trusting it.
- **WCS.** Exposures from the 1022 visit at MJD 61304.4 have an L2 WCS off by about 195″. The
  target then lands on the wrong pixels, and nothing here detects it.
- **L1 ramps.** `l1.py` and `ramp.py` read and fit raw ramps, but `reduce_target` uses L2 only.
  An L1 cutout has no WCS, so stars and the target must be placed with `siaf.py`. Their catalogue
  must then carry `xabs`/`yabs`. L1 pixels include the 4-pixel reference border, so they are L2
  pixels plus 4.
- **The SIAF version moves L1 positions.** pysiaf 0.25 and 0.30 put 2026amqt about 6 rows
  apart on WFI11. Refine predicted positions with stars rather than fixed offsets.

- **Bad pixels without DO_NOT_USE.** Many bad L2 pixels are flagged only HOT, NO_GAIN_VALUE,
  UNRELIABLE_SLOPE or OTHER_BAD_PIXEL: 13-39% of these sit more than 8σ from their neighbours,
  against 0.2% of unflagged pixels. `cutout.BAD_DQ` masks them along with DO_NOT_USE: 0.4-0.7%
  of pixels on the 2026wpy, 2026zjg and 2026aaqg frames, dropping 0.4-3.4% of trace rows.
  Unflagged pixels more than `neg_clip` (8) σ below the first fit are dropped and the row
  refitted; `nclip` counts them. On those frames the mask removes every pixel the clip used to
  catch. DEAD, LOW_QE, NONLINEAR, NO_FLAT_FIELD and NO_LIN_CORR pixels are mostly bad too, but
  almost all also carry one of the four masked flags (0.02% of pixels do not).
- **Faint targets at the blue end.** Below ~1 µm the sensitivity is lowest, so a background error of a
  few 0.01 DN/s per row becomes 0.2–0.4 µJy. On WFI14, side-band backgrounds 8–80 px out bias
  targets fainter than ~3 µJy by that much, and in either direction depending on crowding.
  A background fitted close to the trace (as here, ±12 px) is the least affected.

## SkyPortal

`skyportal.spectrum_payload` builds the `/api/spectra` body. `skyportal.analysis_results` builds the
`{results, plots}` summary an analysis-service callback returns. The callback contract has no
spectra field, so a bridge must post spectra through the API.
