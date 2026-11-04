"""Digitize a single cropped, two-second ECG trace for research inference."""
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage

from ecg import WINDOW, preprocess


def image_samples(stream):
    """Return 720 relative-amplitude samples; the caller supplies the time scale."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(stream) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ValueError("Upload a PNG, JPEG, or WebP ECG image")
                if image.width * image.height > 12_000_000:
                    raise ValueError("Image must contain at most 12 million pixels")
                image = ImageOps.exif_transpose(image)
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                image = background.convert("RGB")
                image.thumbnail((1600, 800))
                pixels = np.asarray(image, dtype=np.float32)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Cannot read this image. Upload a valid PNG, JPEG, or WebP") from exc

    height, width = pixels.shape[:2]
    if width < 180 or height < 40:
        raise ValueError("ECG image is too small; use at least 180 x 40 pixels")
    # A dark trace on a white background. Pale/red ECG paper grids are excluded.
    dark = (pixels.max(axis=2) < 150) & (pixels.mean(axis=2) < 125)
    labels, count = ndimage.label(dark, structure=np.ones((3, 3)))
    candidates = []
    for index, bounds in enumerate(ndimage.find_objects(labels), start=1):
        if bounds is None:
            continue
        rows, columns = bounds
        span = columns.stop - columns.start
        if span >= width * .65 and rows.stop - rows.start >= 8:
            candidates.append((span, index, bounds))
    if len(candidates) != 1:
        raise ValueError("Could not isolate one ECG trace. Crop to a single continuous dark "
                         "waveform on a light background, without labels or dark grid lines")
    _, index, (rows, columns) = candidates[0]
    trace = labels[rows, columns] == index
    if trace.mean() > .2:
        raise ValueError("Trace is obscured or too thick. Use a clear ECG waveform image")
    positions = np.array([np.median(np.flatnonzero(trace[:, x]))
                          if trace[:, x].any() else np.nan
                          for x in range(trace.shape[1])])
    valid = np.isfinite(positions)
    if valid.mean() < .95:
        raise ValueError("ECG trace has too many gaps. Upload a clearer cropped image")
    values = -np.interp(np.linspace(0, len(positions) - 1, WINDOW),
                        np.flatnonzero(valid), positions[valid])
    preprocess(values)
    return values.tolist()
