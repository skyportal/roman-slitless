# syntax=docker/dockerfile:1
#
# roman-slitless runtime image for OSG jobs, published to GHCR and synced to CVMFS.
#
# CVMFS serves the image read-only, so the CRDS references the reduction reads are
# baked in under $CRDS_PATH and every cache points at /tmp. Jobs still need MAST and
# the Gaia, 2MASS and Legacy Surveys services.
FROM python:3.12-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/cache \
    CRDS_PATH=/opt/crds \
    ROMAN_SLITLESS_CACHE=/tmp/roman_slitless

WORKDIR /src
COPY . .

RUN python -m pip install --upgrade pip \
    && pip install ".[roman,siaf,plot]"

RUN ROMAN_SLITLESS_CACHE="$CRDS_PATH/references/roman/wfi" python - <<'PY'
from roman_slitless.calib import ABSFLUX, OPTMODEL, reference

for name in (*ABSFLUX.values(), *OPTMODEL.values()):
    print(reference(name))
PY

# Fail the build unless a synthetic prism frame reduces with the baked CRDS tables.
RUN python - <<'PY'
import numpy as np

from roman_slitless.calib import optmodel_stretch
from roman_slitless.pipeline import reduce_frame
from tests.synth import prism_frame

cut, stars = prism_frame(sn_amp=1.0)
fs = reduce_frame(cut, stars)
mid = fs.rows.frac.between(0.15, 0.85)
assert fs.meta["wavelength_from"] == "edges", fs.meta
assert np.isfinite(fs.rows.flam[mid]).all() and (fs.rows.flam[mid] > 0).all()
assert 1.0 < optmodel_stretch("GRISM", "WFI11", 2048, 2048) < 1.1
print("roman-slitless runtime OK:", fs.meta["y_blue"], fs.meta["y_red"])
PY

CMD ["roman-slitless", "--help"]
