# syntax=docker/dockerfile:1
#
# roman-slitless runtime image for OSG jobs, published to GHCR and synced to CVMFS.
#
# Multi-stage build compiles the Rust PyO3 core in a builder stage so the runtime image
# stays lean (no rustc/cargo shipped). CVMFS serves the image read-only, so the CRDS
# references are baked in under $CRDS_PATH and every cache points at /tmp.
FROM python:3.12-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup \
    PATH="/root/.cargo/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates build-essential \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock pyproject.toml README.md LICENSE ./
COPY crates ./crates
COPY src ./src

RUN python -m pip install --upgrade pip \
    && pip wheel --no-deps --wheel-dir /wheels .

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
COPY --from=builder /wheels /wheels
COPY tests ./tests

RUN python -m pip install --upgrade pip \
    && pip install "$(echo /wheels/roman_slitless-*.whl)[roman,siaf,plot]" \
    && rm -rf /wheels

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
