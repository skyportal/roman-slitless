"""An HTCondor DAG that runs a field on the OSPool: one extraction job per exposure, then one reduce job.

Each extraction job reads its exposure's detector frames from MAST (about 200 MB each, one at a
time) with the field's catalogues as input, and returns frames_<exposure>.tar. The reduce job
unpacks every tar, combines the spectra and finds lines, returning spectra.npz, lines.csv,
objects.csv and their _null versions. All paths are relative to the field directory, where
`condor_submit_dag field.dag` is run.

The reduce job receives every frame (about 10 MB per detector frame), so it suits fields of up to
a few hundred exposures.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .catalog import exposure_key

IMAGE = "/cvmfs/singularity.opensciencegrid.org/skyportal/roman-slitless:latest"
INPUTS = ("exposures.csv", "catalog.csv", "gaia.csv")
OUTPUTS = ("spectra.npz", "lines.csv", "objects.csv", "lines_null.csv", "objects_null.csv")

RUN_SH = """#!/bin/bash
# extract OBS_ID...: frames/<obs_id>.npz for each frame, packed into frames_$KEY.tar.
# reduce: unpack every frames_*.tar, combine, and find lines in the spectra and their negatives.
set -u
export RAYON_NUM_THREADS=1
step=$1; shift
if [ "$step" = extract ]; then
    key=$1; shift
    roman-slitless -v field extract . --keep-going --obs-id "$@"
    status=$?
    mkdir -p frames
    tar cf "frames_${key}.tar" frames
    exit $status
fi
set -e
for t in frames_*.tar; do tar xf "$t"; done
roman-slitless -v field combine .
roman-slitless -v field lines .
roman-slitless -v field lines . --null
"""


def _submit(image: str, memory: str, disk: str, args: str, inputs: str, outputs: str, name: str) -> str:
    return f"""universe = container
container_image = {image}
executable = run.sh
arguments = {args}
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
transfer_input_files = {inputs}
transfer_output_files = {outputs}
output = logs/{name}.out
error = logs/{name}.err
log = logs/field.log
request_cpus = 1
request_memory = {memory}
request_disk = {disk}
queue
"""


def write_dag(field: Path, per_job: int = 1, max_jobs: int = 100, image: str = IMAGE, memory: str = "4GB",
              reduce_memory: str = "8GB") -> Path:
    """Write field.dag, extract.sub, reduce.sub and run.sh into the field directory; returns the DAG path.

    per_job: exposures per extraction job (18 detector frames each).
    """
    field = Path(field)
    for f in INPUTS:
        if not (field / f).exists():
            raise FileNotFoundError(f"{field / f} is missing; run `roman-slitless field init` first")
    exp = pd.read_csv(field / "exposures.csv")
    groups = exp.groupby(exp.obs_id.map(exposure_key)).obs_id.apply(list)
    keys = list(groups.index)
    jobs = [keys[k:k + per_job] for k in range(0, len(keys), per_job)]
    (field / "logs").mkdir(exist_ok=True)
    (field / "tars").mkdir(exist_ok=True)
    run = field / "run.sh"
    run.write_text(RUN_SH)
    run.chmod(0o755)
    (field / "extract.sub").write_text(_submit(
        image, memory, "4GB", "extract $(key) $(obs_ids)", ",".join(INPUTS), "frames_$(key).tar", "$(key)")
        .replace("queue", 'transfer_output_remaps = "frames_$(key).tar = tars/frames_$(key).tar"\nqueue'))
    names = [f"ex{n:04d}" for n in range(len(jobs))]
    tars = [f"tars/frames_{name}.tar" for name in names]
    (field / "reduce.sub").write_text(_submit(
        image, reduce_memory, f"{max(4, 1 + len(exp) // 30)}GB", "reduce", ",".join(["catalog.csv", *tars]),
        ",".join(OUTPUTS), "reduce"))
    lines = []
    for name, js in zip(names, jobs):
        obs = " ".join(o for k in js for o in groups[k])
        lines += [f"JOB {name} extract.sub", f'VARS {name} key="{name}" obs_ids="{obs}"', f"CATEGORY {name} extract",
                  f"RETRY {name} 2"]
    lines += ["JOB reduce reduce.sub", f"PARENT {' '.join(names)} CHILD reduce", f"MAXJOBS extract {max_jobs}"]
    dag = field / "field.dag"
    dag.write_text("\n".join(lines) + "\n")
    return dag
