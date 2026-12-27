"""Host-galaxy cross-dispersion profiles from direct images, resampled onto a Roman cutout's pixel grid.

Roman's own images are preferred: at ground-based resolution (about 10 px) the light of a sharp neighbour a few
pixels from the target spreads over it, and the fit answers with a negative target spectrum.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from .cutout import Cutout

log = logging.getLogger(__name__)

HOST_BANDS = ("F129", "F158", "F106", "F146", "F184", "F087")
HOST_IMAGES = 4
STEP = 0.1  # px between profile samples: the fit interpolates linearly, and at 1 px that misses a sharp peak by 10%
HALF_IMAGE = 140  # px: covers the profile's +-90 rows by +-60 columns at any roll angle


def roman_images(ra: float, dec: float, n: int = HOST_IMAGES, workers: int = 4) -> list[Cutout]:
    """Up to n cutouts of Roman L2 images around the position, spread over epochs, in the order of HOST_BANDS.

    Empty when MAST lists none; OSError when it lists some and none can be read.
    """
    from .l2 import l2_cutout
    from .mast import find_exposures

    exps = find_exposures(ra, dec, elements=HOST_BANDS, calib_level=2)
    names = []
    for band in HOST_BANDS if len(exps) else ():
        ids = list(exps.obs_id[exps.filters == band])
        names += [ids[k] for k in sorted({0, len(ids) // 2, len(ids) - 1})] if ids else []

    errors = []

    def get(obs):
        try:
            return l2_cutout(obs, ra, dec, half_x=HALF_IMAGE, half_y=HALF_IMAGE)
        except Exception as ex:  # the other images still give a host
            log.warning("%s: no host image: %s", obs, ex)
            errors.append(ex)
            return None

    with ThreadPoolExecutor(workers) as ex:
        images = [c for c in ex.map(get, names[:n]) if c is not None and c.wcs is not None]
    if errors and not images:
        raise OSError(f"none of the {len(names[:n])} Roman images could be read: {errors[-1]}")
    return images


def without_target(cut: Cutout, radius: float = 3.2, ring: tuple[float, float] = (4.0, 6.5)) -> np.ndarray:
    """The sky-subtracted image with bad pixels filled from their nearest good neighbour and the target's own
    light replaced by the median of the ring around it, so that a transient in the image is not host light."""
    d = np.where(cut.good(), cut.sci, np.nan).astype(float)
    if not np.isfinite(d).any():
        raise ValueError("no good pixels in the image")
    d -= np.nanmedian(d)
    yy, xx = np.indices(d.shape)
    r = np.hypot(xx - cut.xpix, yy - cut.ypix)
    around = d[(r >= ring[0]) & (r < ring[1])]
    if np.isfinite(around).any():
        d[r < radius] = np.nanmedian(around)
    bad = ~np.isfinite(d)
    if bad.any():
        d = d[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))]
    return d


def roman_host_profile(images: list[Cutout], cut: Cutout, xrange=(-60, 60),
                       yrange=(-90, 90)) -> tuple[np.ndarray, np.ndarray]:
    """`host_profile` from Roman images: the median of their profiles, so one bad image does not shape it."""
    if cut.wcs is None:
        raise ValueError("a host profile needs a cutout with a WCS")
    dx = np.linspace(xrange[0], xrange[1], round((xrange[1] - xrange[0]) / STEP) + 1)
    gx, gy = np.meshgrid(dx, np.arange(yrange[0], yrange[1] + 1))
    ra, dec = cut.wcs.all_pix2world(cut.xpix + gx, cut.ypix + gy, 0)
    profs = []
    for im in images:
        lx, ly = im.wcs.all_world2pix(ra, dec, 0)
        p = map_coordinates(without_target(im), [ly, lx], order=3, cval=0.0).sum(axis=0)
        if np.isfinite(p).all() and p.max() > 0:
            profs.append(p / p.max())
    if not profs:
        raise ValueError("no host light in the images")
    prof = np.median(profs, axis=0)
    prof = np.clip(prof - np.percentile(prof, 5), 0, None)
    if prof.max() <= 0:
        raise ValueError("no host light in the images")
    return dx, prof / prof.max()


def host_profile(image: np.ndarray, image_wcs, cut: Cutout, xrange=(-60, 60), yrange=(-90, 90),
                 mask_dx=()) -> tuple[np.ndarray, np.ndarray]:
    """The image summed along detector y on the Roman grid around the target: (dx in px, profile with peak 1).

    A dispersed host adds this profile, scaled per row, beside the point source. `mask_dx` lists
    (lo, hi) ranges of dx, e.g. compact neighbours fitted separately, interpolated over.
    """
    w = cut.wcs
    if w is None:
        raise ValueError("a host profile needs a cutout with a WCS")
    gx, gy = np.meshgrid(np.arange(xrange[0], xrange[1] + 1), np.arange(yrange[0], yrange[1] + 1))
    ra, dec = w.all_pix2world(cut.xpix + gx, cut.ypix + gy, 0)
    lx, ly = image_wcs.all_world2pix(ra, dec, 0)
    yy, xx = np.indices(image.shape)
    rr = np.hypot(xx - image.shape[1] / 2, yy - image.shape[0] / 2)
    sky = np.nanmedian(image[rr > 0.45 * min(image.shape)])
    prof = map_coordinates(np.nan_to_num(image - sky), [ly, lx], order=1, cval=0.0).sum(axis=0)
    dx = np.arange(xrange[0], xrange[1] + 1).astype(float)
    for lo, hi in mask_dx:
        m = (dx >= lo) & (dx <= hi)
        prof[m] = np.interp(dx[m], dx[~m], prof[~m])
    prof = np.clip(prof, 0, None)
    if prof.max() <= 0:
        raise ValueError("no host light in the image")
    return dx, prof / prof.max()
