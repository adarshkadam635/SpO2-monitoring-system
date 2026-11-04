# Pulse: local ECG health observatory

**Live dashboard:** [Open on Vercel](https://sp-o2-monitoring-system.vercel.app)

A runnable Flask dashboard and TensorFlow CNN + LSTM training pipeline for the
MIT-BIH ECG recordings supplied in `archive/`. Python 3.12 is recommended.
Dataset reference: [MIT-BIH Arrhythmia Database on PhysioNet](https://physionet.org/content/mitdb/1.0.0/).

The local `archive/` dataset, trained `artifacts/`, virtual environment and caches
are excluded from Git. The `recordings/` directory includes losslessly compressed
first-lead signals and supported beat annotations for all 44 non-paced records,
so recording selection, beat analysis and replay work after cloning and on the
hosted dashboard. Local CSVs take precedence when available. Supply the original
CSV recordings and matching annotation files in `archive/` to regenerate the
bundle with `python scripts/export_recordings.py`.

## Start on Windows

After setup, double-click `START.bat` and keep its console window open.
Then open http://127.0.0.1:5000. The launcher automatically uses the project's
Python environment, even if another Python version is installed globally.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000. If the environment and model already exist, only the
last command is needed. `start.ps1` also starts the app using the local environment.
The server binds only to your computer and runs without debug mode.
Runtime temporary files and Matplotlib caches are kept under `.cache/` inside
the project. A restrictive execution sandbox can still block Keras temporary
file operations; training and verification can require an approved run outside
that sandbox. Normal terminal use does not need administrator privileges.
`setup.ps1` automates environment creation, installation, training, and verification.
Use `setup.ps1 -SkipTraining` to install dependencies only. It temporarily disables
`PIP_NO_INDEX` for its own process and restores the previous value afterward.

## Features

- Explore local recordings, select annotated beats, and replay sequential windows.
- View the original ECG waveform and actual model predictions.
- Compare predictions with the supplied reference beat annotations.
- Inspect held-out evaluation metrics, partitions, and a confusion matrix.
- Upload a JSON ECG window or a cropped ECG waveform image, and export results as JSON.
- Responsive, keyboard-accessible interface with pause controls and reduced-motion support.

The dashboard intentionally displays SpO2 as unavailable. This dataset contains
ECG, not oxygen-saturation measurements. No hardware acquisition, live sensor
integration, or SpO2 training labels are provided. Predictions are a research
demonstration, not clinically validated diagnoses.

## Training

Web inference uses the compact trained weights in `model/` and NumPy, without
TensorFlow. Training installs the additional dependencies in
`requirements-training.txt`. Training refreshes both `artifacts/` (Keras) and
`model/` (deployment weights and metrics); commit the refreshed `model/` files
when deploying a newly trained model. To export an existing Keras model, run
`.venv\Scripts\python.exe scripts/export_model.py`.

```powershell
.\.venv\Scripts\python.exe train.py --epochs 15 --max-per-record 2000
```

The default run uses up to 600 randomly selected beats from each non-paced record
and five epochs, with early stopping on validation loss. It saves
`artifacts/ecg_model.keras` and `artifacts/metrics.json`. Restart the server after
retraining so it loads the new model. Training requires local CSV files and
matching annotation text files; it does not download a second copy of MIT-BIH.
The duplicate `archive/mitbih_database/` directory is not used.

Each example is 720 samples (2 seconds at 360 Hz), centered on an annotated beat.
Each window is normalized separately and reduced to 180 values by averaging
groups of four samples. Training and inference share the same preprocessing.
The binary target is the **center beat**: `N` versus `A`, `V`, `L`, or `R`.
Other annotation symbols are omitted. Records 102, 104, 107, and 217 are excluded
because this experiment does not model paced beats.

Splits are grouped by record, with records 201 and 202 grouped together as one
patient. Test records are held out before a separate validation split. This
prevents overlapping windows or that known repeated patient from crossing
partitions. This is a seeded research split, not a published benchmark protocol.
Class weights are derived only from training labels. Metrics use a fixed 0.5
threshold and report abnormal-class precision, recall, F1, balanced accuracy,
ROC AUC, and the confusion matrix in `[normal, abnormal]` order.

The model score is not a calibrated medical probability. Other beats can occur
within a 2-second window; the target still describes only its center beat.

## Upload format

Upload JSON with `sample_rate: 360` and `samples`: exactly 720 finite numeric
values representing one lead, with the target beat centered in the window.
Use `static/example-window.json` for a real dataset-derived example. Wrong
lengths, flat signals, non-numeric values, and other sample rates are rejected.
The upload API is `POST /api/analyze` with `Content-Type: application/json`.
No upload files are retained on disk.

### ECG image uploads

Select a PNG, JPEG or WebP image (up to 8 MB and 12 million pixels) using the
same upload control. First check the confirmation that the cropped trace spans
exactly two seconds. Use one continuous dark waveform on a light background,
with the target beat centered; crop out text, other leads and dark grid lines.
Pale red paper grids are supported. Whole reports, photographs with perspective
distortion, and arbitrary images are not supported.

The app digitizes the trace to 720 relative-amplitude samples and runs the existing
model, displaying the recovered waveform, classification and abnormal score.
The two-second time scale is supplied by the user, not detected from the image.
Image digitization is approximate and image prediction accuracy has not been
evaluated; the model was trained on digital ECG. This feature does not read SpO2
values or diagnose images. Unreadable images return an error.

The image API is `POST /api/analyze-image` using multipart form fields `image`
(file) and `duration_seconds` (`2`). Images are processed in memory, not saved.

## Notebook

`SpO2.ipynb` uses the same local training and preprocessing code. Select the
project's `.venv` Python interpreter in your notebook editor. Dependencies include
an IPython kernel for editors such as VS Code. The original Colab-only paths,
automatic remote downloads, stale outputs, and single-record random split have
been replaced.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

After a successful run, `setup.ps1` writes the installed dependency versions to
`requirements-lock.txt`.

## Vercel deployment

Deploy this repository as a Flask application using `app.py`. Keep the install
command at its default (`pip install -r requirements.txt`); do not install
`requirements-training.txt` or `requirements-lock.txt` in the web deployment.
The runtime requires only Flask, NumPy, Pillow and SciPy. The committed `model/`
directory contains the trained weights and evaluation report, so uploads work
without TensorFlow or the local dataset. `vercel.json` and `.vercelignore` exclude
training data, environments and caches from the deployment.

Hosted mode supports ECG image and JSON uploads, plus recording selection,
beat analysis and replay using the bundled `recordings/` data. Vercel image uploads are limited
to 4 MB to leave room for multipart overhead under the platform request limit;
local uploads remain limited to 8 MB. Temporary files use the system temporary
directory on Vercel because the deployed source is read-only.

## Network troubleshooting

Installation needs access to both `pypi.org` and `files.pythonhosted.org`.
`PIP_NO_INDEX=1` prevents normal package resolution. In a PowerShell session,
set `$env:PIP_NO_INDEX = '0'` before installing if that setting is present.
A wheel download timeout is a network failure; the application and training
cannot run until the required packages are installed.
If official PyPI downloads time out, the Tsinghua PyPI mirror can be selected
explicitly: `./setup.ps1 -IndexUrl https://pypi.tuna.tsinghua.edu.cn/simple`.

Original notebook project authors: Mohan Gudibandi and Adarsh Kadam.
