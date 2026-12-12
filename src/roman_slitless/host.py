"""Host-galaxy cross-dispersion profiles from ground-based images, resampled onto a Roman cutout's pixel grid."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from .cutout import Cutout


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
