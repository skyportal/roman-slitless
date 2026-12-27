"""Command line: find exposures, cut out frames, extract spectra and write SkyPortal payloads."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd


def _find(a):
    from .mast import find_exposures

    df = find_exposures(a.ra, a.dec, elements=tuple(e.upper() for e in a.elements), calib_level=a.level)
    cols = ["obs_id", "filters", "calib_level", "t_mid", "t_exptime", "detector"]
    print(df[cols].to_string(index=False) if len(df) else "no exposures")


def _cutout(a):
    from .l2 import l2_cutout

    cut = l2_cutout(a.obs_id, a.ra, a.dec, half_x=a.half_x, half_y=a.half_y)
    if cut is None:
        sys.exit(f"({a.ra}, {a.dec}) is not on {a.obs_id}")
    cut.to_fits(a.output)
    print(f"{a.output}: {cut.sci.shape[0]} x {cut.sci.shape[1]} px, {cut.meta['NBYTES'] / 1e6:.1f} MB read")


def _zeroth(a):
    import numpy as np

    from . import catalogs
    from .gdps import zeroth_order_sky

    ra, dec = zeroth_order_sky(a.obs_id, a.x, a.y)
    if not np.isfinite(ra):
        sys.exit(f"the optical model has no source for a zeroth order at ({a.x:g}, {a.y:g})")
    print(f"{ra:.6f} {dec:+.6f}")
    g = catalogs.gaia(ra, dec, a.radius / 3600)
    g["sep_arcsec"] = np.hypot((g.ra - ra) * np.cos(np.radians(dec)), g.dec - dec) * 3600
    cols = ["id", "ra", "dec", "mag", "sep_arcsec"]
    print(g.sort_values("sep_arcsec")[cols].round(5).to_string(index=False) if len(g)
          else f"no Gaia star (G < 20) within {a.radius:g} arcsec")


def _extract(a):
    from .cutout import Cutout
    from .pipeline import reduce_target
    from .skyportal import analysis_results, jsonable

    out = Path(a.output)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    cutouts = [Cutout.from_fits(p) for p in a.cutout] if a.cutout else None
    stars = pd.read_csv(a.gaia) if a.gaia else None
    tmass = pd.read_csv(a.tmass) if a.tmass else None
    res = reduce_target(a.ra, a.dec, elements=a.elements, obs_ids=a.obs_id, host=None if a.no_host else a.host,
                        bin_nm=a.bin, cutouts=cutouts, stars=stars, tmass=tmass, trace_shift=a.trace_shift,
                        reject_doubled=not a.keep_doubled, gdps=a.gdps)
    for f in res.frames:
        f.rows.to_csv(out / "frames" / f"{f.meta['obs_id']}.csv", index=False)
    for el, c in res.combined.items():
        c.to_csv(out / f"{el.lower()}_combined.csv", index=False)
    summary = analysis_results(res)["results"]
    summary["frames"] = jsonable([f.meta for f in res.frames])
    (out / "summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False))
    if a.plot:
        from .plot import quicklook

        quicklook(res, out / "quicklook.png", title=f"{a.ra:.5f} {a.dec:+.5f}", bin_nm=a.bin)
    for el, s in summary["elements"].items():
        print(f"{el}: {s['nframes']} frames, median S/N per bin {s['median_snr_per_bin']}")
    for k, v in res.failed.items():
        print(f"failed {k}: {v}")


def _payload(a):
    from .skyportal import spectrum_payload
    from .spectrum import FrameSpectrum

    comb = pd.read_csv(a.combined)
    summary = json.loads(Path(a.summary).read_text())
    el = Path(a.combined).name.split("_")[0].upper()
    frames = [FrameSpectrum(pd.DataFrame(), m) for m in summary["frames"] if m["element"] == el]
    body = spectrum_payload(a.obj_id, comb, frames, a.instrument_id, a.group_ids, label=a.label)
    print(json.dumps(body, indent=1))


def _field(a):
    from .field import catalog, combine, dag, extract, lines

    if a.step == "init":
        n = catalog.build(a.program, Path(a.field), mag_max=a.mag_max, with_desi=not a.no_desi, sources=a.catalog,
                          roman_mag_max=a.roman_mag_max)
        print(", ".join(f"{k} {v}" for k, v in n.items()))
    elif a.step == "extract":
        done = extract.run(Path(a.field), a.obs_id, Path(a.fits_dir) if a.fits_dir else None, overwrite=a.overwrite,
                           reject_doubled=not a.keep_doubled, keep_going=a.keep_going)
        print(f"{len(done)} frames extracted")
    elif a.step == "combine":
        print(f"{combine.run(Path(a.field), a.row_shift, a.max_gb)} sources combined")
    elif a.step == "lines":
        n, m = lines.run(Path(a.field), null=a.null)
        print(f"{n} sources, {m} line candidates" + (" (negated spectra)" if a.null else ""))
    elif a.step == "dag":
        d = dag.write_dag(Path(a.field), per_job=a.per_job, max_jobs=a.max_jobs, image=a.image, memory=a.memory,
                          reduce_memory=a.reduce_memory)
        print(f"{d}: submit from {d.parent} with condor_submit_dag {d.name}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="roman-slitless", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("find", help="slitless exposures covering a position")
    s.add_argument("ra", type=float)
    s.add_argument("dec", type=float)
    s.add_argument("--elements", nargs="+", default=["PRISM", "GRISM"])
    s.add_argument("--level", type=int, default=2)
    s.set_defaults(func=_find)

    s = sub.add_parser("cutout", help="write an L2 cutout read from MAST with ranged reads")
    s.add_argument("obs_id")
    s.add_argument("ra", type=float)
    s.add_argument("dec", type=float)
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--half-x", type=int, default=4096)
    s.add_argument("--half-y", type=int, default=600)
    s.set_defaults(func=_cutout)

    s = sub.add_parser("zeroth", help="sky position of the source whose grism zeroth order falls at a pixel")
    s.add_argument("obs_id")
    s.add_argument("x", type=float, help="0-based detector pixel")
    s.add_argument("y", type=float)
    s.add_argument("--radius", type=float, default=5.0, help="arcsec, for the Gaia stars listed")
    s.set_defaults(func=_zeroth)

    s = sub.add_parser("extract", help="extract the spectrum of a point source")
    s.add_argument("ra", type=float)
    s.add_argument("dec", type=float)
    s.add_argument("-o", "--output", required=True, help="output directory")
    s.add_argument("--elements", nargs="+", default=["PRISM", "GRISM"])
    s.add_argument("--obs-id", nargs="+", help="only these exposures")
    s.add_argument("--cutout", nargs="+", help="use cutout FITS files instead of MAST")
    s.add_argument("--gaia", help="Gaia CSV (id, ra, dec, mag) instead of querying the archive")
    s.add_argument("--tmass", help="2MASS CSV (ra, dec, j_m, h_m, ph_qual) instead of querying IRSA")
    s.add_argument("--no-host", action="store_true", help="fit a linear background only")
    s.add_argument("--host", choices=("auto", "roman", "legacy"), default="auto",
                   help="images for the host model: Roman's own where they exist, else Legacy Surveys (auto)")
    s.add_argument("--trace-shift", type=float, help="trace x offset (px) from the star-plane prediction")
    s.add_argument("--keep-doubled", action="store_true", help="extract frames with doubled or blurred star traces")
    s.add_argument("--gdps", action=argparse.BooleanOptionalAction, default=True,
                   help="place traces from the pointing with the SSC optical models, and grism wavelengths "
                        "from the GDPS model (--no-gdps: wide search and edge-based wavelengths)")
    s.add_argument("--bin", type=float, default=25.0, help="combined bin width (nm)")
    s.add_argument("--plot", action="store_true")
    s.set_defaults(func=_extract)

    s = sub.add_parser("payload", help="SkyPortal /api/spectra JSON from an extract output")
    s.add_argument("combined", help="<element>_combined.csv")
    s.add_argument("summary", help="summary.json")
    s.add_argument("--obj-id", required=True)
    s.add_argument("--instrument-id", type=int, required=True)
    s.add_argument("--group-ids", type=int, nargs="*", default=[])
    s.add_argument("--label")
    s.set_defaults(func=_payload)

    s = sub.add_parser("field", help="extract every catalogued source in a program's grism frames")
    fs = s.add_subparsers(dest="step", required=True)
    f = fs.add_parser("init", help="exposures from MAST, source catalogue, Gaia and DESI catalogues")
    f.add_argument("program", help="proposal id, e.g. 1042")
    f.add_argument("field", help="field directory")
    f.add_argument("--catalog", choices=["legacy", "roman", "both"], default="legacy",
                   help="sources from Legacy DR10, from the program's own Roman imaging catalogues (Legacy photo-z "
                        "matched where it covers), or Legacy plus the Roman sources it lacks")
    f.add_argument("--mag-max", type=float, default=24.5, help="faintest Legacy z (AB)")
    f.add_argument("--roman-mag-max", type=float, default=25.5,
                   help="faintest Roman source, AB at 1.4 um interpolated between its bands")
    f.add_argument("--no-desi", action="store_true")
    f = fs.add_parser("extract", help="frames/<obs_id>.npz for each detector frame")
    f.add_argument("field")
    f.add_argument("--obs-id", nargs="+", help="only these frames")
    f.add_argument("--fits-dir", help="read <obs_id>.fits from here when present instead of MAST")
    f.add_argument("--overwrite", action="store_true")
    f.add_argument("--keep-doubled", action="store_true", help="extract frames with doubled or blurred star traces")
    f.add_argument("--keep-going", action="store_true", help="record a failed frame as refused and continue")
    f = fs.add_parser("combine", help="spectra.npz: per-source f_lambda combined over frames")
    f.add_argument("field")
    f.add_argument("--row-shift", type=float, default=0.55, help="rows to shift GDPS y(lambda) by")
    f.add_argument("--max-gb", type=float, default=4.0, help="per-frame spectra held in memory at once")
    f = fs.add_parser("lines", help="lines.csv and objects.csv: line candidates and redshifts")
    f.add_argument("field")
    f.add_argument("--null", action="store_true", help="search the negated spectra (false-positive counts)")
    f = fs.add_parser("dag", help="HTCondor DAG for the OSPool: one job per exposure, then a reduce job")
    f.add_argument("field")
    f.add_argument("--per-job", type=int, default=1, help="exposures per extraction job")
    f.add_argument("--max-jobs", type=int, default=100, help="extraction jobs reading MAST at once")
    f.add_argument("--image", default="/cvmfs/singularity.opensciencegrid.org/skyportal/roman-slitless:latest")
    f.add_argument("--memory", default="4GB", help="per extraction job; crowded Galactic fields need about 10GB")
    f.add_argument("--reduce-memory", default="8GB", help="for the reduce job, which combines in 4 GB chunks")
    s.set_defaults(func=_field)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    a.func(a)


if __name__ == "__main__":
    main()
