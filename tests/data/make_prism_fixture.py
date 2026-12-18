"""Write prism_1089_wfi15_star.fits.gz: an L2 prism strip around one isolated program 1089 star.

Gaia DR3 5222594302531264256 (G 15.7) on r0108905039001002001_0001_wfi15_prism (cal 1.2.0,
WFI_CEN, 67 s). Its red edge sits 151 rows below the WCS row, past the wide search's window.
The strip keeps the rows of its trace and 61 columns about it, with the pointing keywords and
the SIP WCS shifted to the strip. Needs the `roman` extra and MAST access.
"""

from pathlib import Path

from astropy.io import fits

from roman_slitless.l2 import l2_cutout

OBS = "r0108905039001002001_0001_wfi15_prism"
RA, DEC = 138.2554403632694, -70.02350499094449
ROWS = (-230, 130)  # about the star's WCS row
HALF = 30  # columns about the trace

cut = l2_cutout(OBS, RA, DEC, half_x=4096, half_y=250)
x, y = cut.xpix, cut.ypix
# The trace runs about 82 px left of the WCS position on this detector.
xc = int(round(x - 82))
r0, c0 = int(y) + ROWS[0], xc - HALF
sl = (slice(r0, int(y) + ROWS[1]), slice(c0, xc + HALF + 1))
hdr = cut.header.copy()
hdr["CRPIX1"] -= c0
hdr["CRPIX2"] -= r0
meta = {k: v for k, v in cut.meta.items() if v is not None}
meta.update(X0=cut.x0 + c0, Y0=cut.y0 + r0, XPIX=x - c0, YPIX=y - r0)
hdus = [fits.PrimaryHDU(header=fits.Header(meta))]
for name, arr in (("SCI", cut.sci[sl]), ("ERR", cut.err[sl]), ("DQ", cut.dq[sl])):
    # Lossy quantisation keeps float noise at 1/16 of its sigma; DQ is lossless.
    hdus.append(fits.CompImageHDU(arr, header=hdr, name=name, quantize_level=16.0))
out = Path(__file__).with_name("prism_1089_wfi15_star.fits.gz")
fits.HDUList(hdus).writeto(out, overwrite=True)
print(out, cut.sci[sl].shape, f"{out.stat().st_size / 1e3:.0f} kB")
