#!/usr/bin/env python3
r"""
resampling.py - how much native detail survives a round trip through a working resolution.

    native -> down to S by area averaging -> up to native by bilinear -> compare to native

Justifies the working resolution: if a channel's high-frequency structure survives the round trip,
scoring at that resolution does not discard the structure being measured. actin_retention.py,
offset_check.py and nuclei_crossdate.py import it, so the round trip is defined once.

Pearson is imported rather than redefined, so every correlation in the study comes from one function.
"""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from metrics import pearson


def roundtrip(img, S):
    """Area down to `S`, bilinear back to native size; a copy of `img` if native is not above `S`."""
    N = img.shape[0]
    if N <= S:
        return img.copy()
    t = torch.from_numpy(img.astype("float32"))[None, None]
    t = F.interpolate(t, size=(S, S), mode="area")
    t = F.interpolate(t, size=(N, N), mode="bilinear", align_corners=False)
    return t[0, 0].numpy().astype(np.float64)


def highpass(img, native):
    """Image minus a Gaussian blur whose sigma scales with `native` (at least 2 pixels)."""
    return img - gaussian_filter(img, max(2.0, native / 128.0))


def retention(native_img, S, mask):
    N = native_img.shape[0]
    restored = roundtrip(native_img, S)
    hp_n = highpass(native_img, N); hp_r = highpass(restored, N)
    en = float((hp_r[mask] ** 2).sum() / ((hp_n[mask] ** 2).sum() + 1e-12))
    corr = pearson(hp_n[mask], hp_r[mask])
    return en, corr
