# Bundled MIT-BIH ECG recordings

Source: Moody, G., & Mark, R. (2005). MIT-BIH Arrhythmia Database (version 1.0.0).
PhysioNet. https://doi.org/10.13026/C2F305
https://physionet.org/content/mitdb/1.0.0/

Original publication: Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia
Database. IEEE Engineering in Medicine and Biology Magazine. 2001;20(3):45–50.
https://doi.org/10.1109/51.932724

The source database is made available under the Open Data Commons Attribution
License v1.0: https://physionet.org/content/mitdb/view-license/1.0.0/
This directory contains a derived, losslessly compressed subset of that database.
Credit the original database and retain this attribution when redistributing it.

Each NPZ contains the first ECG lead at 360 Hz, the original sample positions,
and the supported beat symbols N, A, V, L and R from the project's existing CSV
and annotation files. Signals retain their original digital amplitude and length;
no resampling or synthetic samples are introduced. Records 102, 104, 107 and 217
are excluded because paced recordings are outside this model's scope.

Regenerate from the local archive with `python scripts/export_recordings.py`.
These files support research replay and are not live sensor measurements.
