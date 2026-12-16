"""Write gdps_1014_wfi11_star.fits.gz: an L2 grism strip around one isolated program 1014 star.

Gaia DR3 4691714938624747392 (G 13.9) on r0101401001001011001_0001_wfi11_grism (cal 1.2.0, 298 s).
The strip keeps the rows of its first-order trace and 61 columns about it, with the pointing
keywords and the SIP WCS shifted to the strip. Needs the `roman` extra and MAST access.
"""

from pathlib import Path

import numpy as np
from astropy.io import fits

from roman_slitless.l2 import l2_cutout

OBS = "r0101401001001011001_0001_wfi11_grism"
RA, DEC = 13.682412192679974, -70.20612895662349
ROWS = (-520, 480)  # about the star's WCS row
HALF = 30  # columns about the trace

cut = l2_cutout(OBS, RA, DEC, half_x=4096, half_y=560)
x, y = cut.xpix, cut.ypix
# The trace runs about 68 px right of the WCS position on this detector.
xc = int(round(x + 68))
r0, c0 = int(y) + ROWS[0], xc - HALF
sl = np.s_[r0:int(y) + ROWS[1], c0:xc + HALF + 1]
hdr = cut.header.copy()
hdr["CRPIX1"] -= c0
hdr["CRPIX2"] -= r0
meta = {k: v for k, v in cut.meta.items() if v is not None}
meta.update(X0=cut.x0 + c0, Y0=cut.y0 + r0, XPIX=x - c0, YPIX=y - r0)
hdus = [fits.PrimaryHDU(header=fits.Header(meta))]
for name, arr in (("SCI", cut.sci[sl]), ("ERR", cut.err[sl]), ("DQ", cut.dq[sl])):
    # Lossy quantisation keeps float noise at 1/16 of its sigma; DQ is lossless.
    hdus.append(fits.CompImageHDU(arr, header=hdr, name=name, quantize_level=16.0))
out = Path(__file__).with_name("gdps_1014_wfi11_star.fits.gz")
fits.HDUList(hdus).writeto(out, overwrite=True)
print(out, cut.sci[sl].shape, f"{out.stat().st_size / 1e3:.0f} kB")
