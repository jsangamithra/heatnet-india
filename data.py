"""Read the downloaded GeoTIFF stacks and build PyTorch datasets."""
from __future__ import annotations

import glob
import os
import re
import warnings

import numpy as np
import pandas as pd

from .gee import NODATA
from .physics import kelvin_to_celsius, rh_from_dewpoint, stull_wetbulb

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch, Dataset = None, object


def read_tif(path):
    """Return (array[bands, H, W] float32 with NaN for nodata, band_names, transform)."""
    import json
    import rasterio
    with rasterio.open(path) as src:
        arr = src.read().astype("float32")
        names = list(src.descriptions)
        transform = src.transform
    sidecar = path + ".bands.json"      # written by the Colab notebook: exact GEE band names
    if os.path.exists(sidecar):
        with open(sidecar) as f:
            names = json.load(f)
    arr[arr <= NODATA + 1] = np.nan
    return arr, names, transform


_DATE_RE = re.compile(r"(\d{8})T\d{2}")


def load_era5_stack(folder):
    """Load all ERA5-Land half-month files into one (time, 2, H, W) array in deg C.

    Returns (data, dates, transform) with channel 0 = T2m, channel 1 = dewpoint.
    """
    files = sorted(glob.glob(os.path.join(folder, "era5land_*.tif")))
    if not files:
        raise FileNotFoundError(f"No era5land_*.tif in {folder}")
    days, dates, transform = [], [], None
    for f in files:
        arr, names, transform = read_tif(f)
        by_date = {}
        for i, n in enumerate(names):
            m = _DATE_RE.search(n or "")
            if not m:
                continue
            var = "t" if n.endswith("_temperature_2m") and "dewpoint" not in n else "td"
            by_date.setdefault(m.group(1), {})[var] = arr[i]
        for d in sorted(by_date):
            if {"t", "td"} <= set(by_date[d]):
                days.append(np.stack([by_date[d]["t"], by_date[d]["td"]]))
                dates.append(pd.Timestamp(d))
    data = kelvin_to_celsius(np.stack(days).astype("float32"))
    return data, pd.DatetimeIndex(dates), transform


def targets_from_t_td(t, td):
    """(T, RH, Tw) stacked on axis 0 from T and dewpoint (deg C)."""
    td = np.minimum(td, t)
    rh = rh_from_dewpoint(t, td)
    tw = stull_wetbulb(t, rh)
    return np.stack([t, rh, tw]).astype("float32")


def sample_bilinear(grid, transform, lat, lon):
    """Bilinear value of a 2-D grid (H, W) at lat/lon, given a north-up affine transform."""
    col = (lon - transform.c) / transform.a - 0.5
    row = (lat - transform.f) / transform.e - 0.5
    c0, r0 = int(np.floor(col)), int(np.floor(row))
    dc, dr = col - c0, row - r0
    h, w = grid.shape
    if not (0 <= r0 < h - 1 and 0 <= c0 < w - 1):
        return np.nan
    v = (grid[r0, c0] * (1 - dr) * (1 - dc) + grid[r0, c0 + 1] * (1 - dr) * dc
         + grid[r0 + 1, c0] * dr * (1 - dc) + grid[r0 + 1, c0 + 1] * dr * dc)
    return float(v)


# ----------------------------------------------------------------------------------
# Stage A pre-training dataset: coarsened ERA5-Land -> native ERA5-Land
# ----------------------------------------------------------------------------------

class SuperResDataset(Dataset):
    """Random crops for learning to sharpen a coarsened field back to native resolution.

    Inputs (channels): coarse T, coarse RH, coarse Tw (block-averaged by `factor`, then
    upsampled bilinearly), elevation (normalised), land mask, sin/cos day-of-year.
    Targets: native T, RH, Tw. Ocean pixels are masked out of the loss.
    """

    def __init__(self, era5, dates, static, years, factor=3, crop=64, samples_per_epoch=2000,
                 seed=0):
        keep = np.isin(dates.year, years)
        self.era5 = era5[keep]
        self.dates = dates[keep]
        self.elev = np.nan_to_num(static["elevation"], nan=0.0) / 1000.0
        self.land = (static["land"] > 0.5).astype("float32")
        self.factor, self.crop, self.n = factor, crop, samples_per_epoch
        self.rng = np.random.default_rng(seed)
        _, _, self.h, self.w = self.era5.shape

    def __len__(self):
        return self.n

    @staticmethod
    def coarsen(x, factor):
        """Block-average (C, H, W) by `factor` with NaN support, then upsample bilinearly."""
        c, h, w = x.shape
        hh, ww = h // factor * factor, w // factor * factor
        blocks = x[:, :hh, :ww].reshape(c, hh // factor, factor, ww // factor, factor)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-ocean blocks are expected
            low = np.nanmean(blocks, axis=(2, 4))
            # fill all-ocean blocks with the crop's mean so coastal pixels are not
            # blended with zeros when upsampling
            fill = np.nanmean(low, axis=(1, 2), keepdims=True)
        low = np.where(np.isfinite(low), low, np.nan_to_num(fill, nan=0.0))
        low_t = torch.from_numpy(low.astype("float32"))[None]
        up = torch.nn.functional.interpolate(low_t, size=(hh, ww), mode="bilinear",
                                             align_corners=False)[0].numpy()
        out = np.zeros_like(x)
        out[:, :hh, :ww] = up
        return out

    def __getitem__(self, _):
        for _attempt in range(20):
            t = self.rng.integers(len(self.era5))
            y0 = self.rng.integers(0, self.h - self.crop)
            x0 = self.rng.integers(0, self.w - self.crop)
            sl = (slice(y0, y0 + self.crop), slice(x0, x0 + self.crop))
            land = self.land[sl]
            if land.mean() > 0.5:
                break
        raw = self.era5[t][:, sl[0], sl[1]]                       # (2, crop, crop)
        target = targets_from_t_td(raw[0], raw[1])                # (3, crop, crop)
        valid = (np.isfinite(target).all(0) & (land > 0.5)).astype("float32")
        target = np.nan_to_num(target, nan=0.0)
        coarse = self.coarsen(np.where(valid[None] > 0, target, np.nan), self.factor)
        doy = self.dates[t].dayofyear / 365.25 * 2 * np.pi
        extra = np.stack([self.elev[sl], land,
                          np.full_like(land, np.sin(doy)), np.full_like(land, np.cos(doy))])
        x = np.concatenate([coarse, extra]).astype("float32")
        return torch.from_numpy(x), torch.from_numpy(target), torch.from_numpy(valid)
