"""Whole-field grism extraction: every catalogued source on every detector of a program.

A field directory holds one program's grism exposures and runs through four steps:

1. `catalog.build`: exposures.csv (MAST), catalog.csv (Legacy DR10 with photo-z, or the program's own Roman
   imaging catalogues via `imaging`, or both), gaia.csv and desi.csv.
2. `extract.extract_frame`: per detector frame, frames/<obs_id>.npz with box counts per trace row.
3. `combine.combine`: spectra.npz, f_lambda on a 1 nm grid, inverse-variance combined over exposures.
4. `lines.find_all`: lines.csv (emission-line candidates) and objects.csv (per-source summary and redshift).

`dag.write_dag` lays out steps 2-4 as an HTCondor DAG for the OSPool.
"""
