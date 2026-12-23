#!/usr/bin/env python3
r"""
metrics.py - the scoring surface: thresholding, Pearson, SSIM, MAE and NRMSE.

Every score is computed inside a supplied mask, so the caller decides the region and this module
does not. SSIM is a full-size windowed map averaged within that mask, not a crop, so the value
depends on the mask but the map does not.

A correlation returns zero when either input has near-zero variance; every score is undefined when
fewer than two pixels are available.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def otsu_threshold(x, bins=256):
    """Otsu's threshold in pure numpy (elementwise/histogram only, no BLAS)."""
    hist, edges = np.histogram(x.ravel(), bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    total = hist.sum()
    if total == 0:
        return float(x.mean())
    w0 = np.cumsum(hist).astype(float); w1 = total - w0
    csum = np.cumsum(hist * centers)
    mu0 = csum / np.maximum(w0, 1e-9); mu1 = (csum[-1] - csum) / np.maximum(w1, 1e-9)
    sigma_b2 = w0 * w1 * (mu0 - mu1) ** 2
    sigma_b2[(w0 == 0) | (w1 == 0)] = 0
    return float(centers[int(np.argmax(sigma_b2))])


def otsu_actin_mask(actin):
    """Otsu mask of the true F-actin, or the whole image if nearly empty; not the evaluation region V."""
    thr = otsu_threshold(actin)
    m = actin > thr
    return m if m.sum() > 50 else np.ones_like(actin, dtype=bool)


def pearson(a, b):
    """Elementwise Pearson r. No np.corrcoef, so OpenBLAS is never invoked."""
    a = a.astype(np.float64) - a.mean()
    b = b.astype(np.float64) - b.mean()
    denom = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def _ssim_map(pred, true, window=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    """Full-size windowed SSIM map (same padding), so it can be averaged inside a mask."""
    ax = torch.arange(window) - (window - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    w = torch.outer(g, g).view(1, 1, window, window)
    x = torch.from_numpy(pred.astype("float32")).view(1, 1, *pred.shape)
    y = torch.from_numpy(true.astype("float32")).view(1, 1, *true.shape)
    p = window // 2
    mux, muy = F.conv2d(x, w, padding=p), F.conv2d(y, w, padding=p)
    mux2, muy2, muxy = mux * mux, muy * muy, mux * muy
    sx = F.conv2d(x * x, w, padding=p) - mux2
    sy = F.conv2d(y * y, w, padding=p) - muy2
    sxy = F.conv2d(x * y, w, padding=p) - muxy
    return (((2 * muxy + C1) * (2 * sxy + C2)) / ((mux2 + muy2 + C1) * (sx + sy + C2)))[0, 0].numpy()


def metrics(pred, true, mask):
    """Masked Pearson, SSIM, MAE, nRMSE between two [0,1] HxW arrays inside a boolean mask."""
    pv, tv = pred[mask], true[mask]
    if pv.size < 2:
        return {"pearson": float("nan"), "ssim": float("nan"), "mae": float("nan"), "nrmse": float("nan")}
    r = pearson(pv, tv) if pv.std() > 1e-8 and tv.std() > 1e-8 else 0.0
    mae = float(np.abs(pv - tv).mean())
    rmse = float(np.sqrt(((pv - tv) ** 2).mean()))
    nrmse = rmse / (float(tv.max() - tv.min()) + 1e-9)
    ssim = float(_ssim_map(pred, true)[mask].mean())
    return {"pearson": r, "ssim": ssim, "mae": mae, "nrmse": nrmse}
