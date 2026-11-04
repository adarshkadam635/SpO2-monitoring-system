"""Shared local-data preprocessing. MIT-BIH signals are ECG, not SpO2."""
from functools import lru_cache
from pathlib import Path
import os
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
# Keras creates temporary HDF5 files when saving/loading .keras archives.
# Keep them inside the workspace: the Windows user temp can be restricted.
TEMP = Path(tempfile.gettempdir()) / "pulse" if os.environ.get("VERCEL") else ROOT / ".cache" / "tmp"
TEMP.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TEMP)
DATA = ROOT / "archive"
PACKAGED_DATA = ROOT / "recordings"
FS = 360
WINDOW = 720
STRIDE = 4
SYMBOLS = {"N": 0, "A": 1, "V": 1, "L": 1, "R": 1}
PACED = {"102", "104", "107", "217"}


def records():
    local = {p.stem for p in DATA.glob("[0-9][0-9][0-9].csv")
             if (DATA / f"{p.stem}annotations.txt").is_file()}
    bundled = {p.stem for p in PACKAGED_DATA.glob("[0-9][0-9][0-9].npz")}
    return sorted(local | bundled)


def has_local_record(record):
    return (DATA / f"{record}.csv").is_file() and (DATA / f"{record}annotations.txt").is_file()


@lru_cache(maxsize=4)
def signal(record):
    if record not in records():
        raise ValueError("Unknown recording")
    if not has_local_record(record):
        with np.load(PACKAGED_DATA / f"{record}.npz", allow_pickle=False) as data:
            return data["samples"].astype(np.float32)
    return np.loadtxt(DATA / f"{record}.csv", delimiter=",", skiprows=1,
                      usecols=1, dtype=np.float32)


@lru_cache(maxsize=48)
def annotations(record):
    if record not in records():
        raise ValueError("Unknown recording")
    if not has_local_record(record):
        with np.load(PACKAGED_DATA / f"{record}.npz", allow_pickle=False) as data:
            return [(int(pos), str(symbol))
                    for pos, symbol in zip(data["positions"], data["symbols"])]
    result = []
    with (DATA / f"{record}annotations.txt").open() as handle:
        next(handle)
        for line in handle:
            parts = line.split()
            if len(parts) >= 3 and parts[1].isdigit() and parts[2] in SYMBOLS:
                result.append((int(parts[1]), parts[2]))
    return result


def preprocess(values):
    x = np.asarray(values, dtype=np.float32)
    if x.shape != (WINDOW,) or not np.isfinite(x).all():
        raise ValueError(f"Provide exactly {WINDOW} finite ECG samples at {FS} Hz")
    spread = float(x.std())
    if spread < 1e-6:
        raise ValueError("ECG window is flat; cannot analyze")
    # Average each four samples before decimation; identical at train/inference.
    return ((x - x.mean()) / spread).reshape(-1, STRIDE).mean(axis=1)


def window(record, beat):
    anns = annotations(record)
    if beat < 0 or beat >= len(anns):
        raise ValueError("Beat index is outside the recording")
    center, symbol = anns[beat]
    start = center - WINDOW // 2
    raw = signal(record)
    if start < 0 or start + WINDOW > len(raw):
        raise ValueError("Beat is too close to the recording boundary")
    return raw[start:start + WINDOW], center, symbol
