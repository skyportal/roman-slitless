"""Quick-look figure of a reduction: each exposure binned, and the combination."""

from __future__ import annotations

import numpy as np

from .spectrum import SI_TO_CGS, default_bins


def quicklook(result, path, title: str | None = None, bin_nm: float = 25.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    els = sorted(result.combined)
    fig, axs = plt.subplots(len(els), 1, figsize=(8, 3.2 * max(len(els), 1)), squeeze=False)
    for ax, el in zip(axs[:, 0], els):
        for f in [f for f in result.frames if f.meta["element"] == el]:
            b = f.binned(edges_nm=default_bins(el, bin_nm))
            ax.plot(b.wavelength_nm, b.flam * SI_TO_CGS * 1e17, color="0.7", lw=1)
        c = result.combined[el]
        ok = np.isfinite(c.flam)
        ax.errorbar(c.wavelength_nm[ok], c.flam[ok] * SI_TO_CGS * 1e17, c.flam_err[ok] * SI_TO_CGS * 1e17,
                    fmt="o-", ms=3, lw=1.2, color="#1f4e79", label=f"{el.lower()} combined")
        ax.axhline(0, color="0.5", lw=0.5)
        ax.set_ylabel(r"$f_\lambda$ ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\AA^{-1}$)")
        ax.legend(frameon=False)
    axs[-1, 0].set_xlabel("observed wavelength (nm)")
    if title:
        axs[0, 0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
