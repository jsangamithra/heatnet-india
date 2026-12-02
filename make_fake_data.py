"""Creates a tiny FAKE dataset with exactly the same file names and formats that
notebook 01 produces. Use it to test notebooks 02 and 03 on your laptop or Kaggle CPU
before the real download finishes:

    python tools/make_fake_data.py /tmp/heatnet_fake
    HEATNET_DATA=/tmp/heatnet_fake  (then run the notebook code)

The numbers are synthetic. Never report results from this data.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from heatnet import cities as C  # noqa: E402
from heatnet.physics import rh_from_dewpoint, stull_wetbulb  # noqa: E402

YEARS = [2022, 2024, 2025]           # one train, the val and the test year
rng = np.random.default_rng(0)


def write_tif(path, arr, names, transform, crs):
    arr = np.where(np.isfinite(arr), arr, -9999).astype("float32")
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                       count=arr.shape[0], dtype="float32", crs=crs, transform=transform,
                       nodata=-9999) as dst:
        dst.write(arr)
    json.dump(names, open(path + ".bands.json", "w"))


def main(out):
    os.makedirs(out, exist_ok=True)
    b, res = C.INDIA_BOX, C.ERA5_RES_DEG
    w, h = int((b["east"] - b["west"]) / res), int((b["north"] - b["south"]) / res)
    tr = from_origin(b["west"], b["north"], res, res)
    lats = b["north"] - (np.arange(h) + 0.5) * res
    lons = b["west"] + (np.arange(w) + 0.5) * res
    LON, LAT = np.meshgrid(lons, lats)
    land = ((LON > 72.5) | (LAT > 21)).astype("float32")        # crude "Arabian Sea"
    elev = np.clip(3000 * np.exp(-((LAT - 34) ** 2) / 8), 0, None) + 50 * rng.random((h, w))
    write_tif(os.path.join(out, "india_static.tif"), np.stack([elev, land]),
              ["elevation", "land"], tr, "EPSG:4326")

    fields = {}
    for year in YEARS:
        days = pd.date_range(f"{year}-05-01", f"{year}-05-15")
        bands, names = [], []
        for d in days:
            t = 30 + 0.4 * (LAT - 20) - elev / 200 + 3 * np.sin(LON / 3 + d.day / 5) \
                + rng.normal(0, 0.5, (h, w))
            td = t - 8 - 6 * (LAT > 24) - rng.random((h, w)) * 3
            t[land < 0.5] = np.nan
            td[land < 0.5] = np.nan
            fields[d] = (t, td)
            tag = d.strftime("%Y%m%dT09")
            bands += [t + 273.15, td + 273.15]
            names += [f"{tag}_temperature_2m", f"{tag}_dewpoint_temperature_2m"]
        write_tif(os.path.join(out, f"era5land_{year}_05_0.tif"), np.stack(bands), names, tr,
                  "EPSG:4326")

    rows = []
    for city, c in C.CITIES.items():
        crs = C.utm_epsg(c["lon"], c["lat"])
        to_utm = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        cx, cy = to_utm.transform(c["lon"], c["lat"])
        n = 120
        str_ = from_origin(cx - n * 50, cy + n * 50, 100, 100)
        static = np.stack([rng.uniform(0, 300, (n, n)), rng.integers(10, 90, (n, n)),
                           rng.uniform(-0.1, 0.8, (n, n)), rng.uniform(-0.4, 0.3, (n, n)),
                           rng.random((n, n)), rng.uniform(0, 30, (n, n))])
        write_tif(os.path.join(out, f"{city}_static100m.tif"), static,
                  ["elevation", "landcover", "ndvi", "ndbi", "built_fraction", "building_height"],
                  str_, crs)
        mtr = from_origin(cx - 12 * 500, cy + 12 * 500, 1000, 1000)
        for year in YEARS:
            days = pd.date_range(f"{year}-05-01", f"{year}-05-15")
            lst = 315 + rng.normal(0, 3, (len(days), 12, 12))
            lst[rng.random(lst.shape) < 0.3] = np.nan                 # "clouds"
            write_tif(os.path.join(out, f"{city}_modis_lst_day_{year}.tif"), lst,
                      [d.strftime("%Y_%m_%d") + "_lst" for d in days], mtr, crs)
        for k in range(2):
            st = f"9999{k}{list(C.CITIES).index(city)}99999"
            lat, lon = c["lat"] + rng.uniform(-0.03, 0.03), c["lon"] + rng.uniform(-0.03, 0.03)
            r = int((b["north"] - lat) / res); q = int((lon - b["west"]) / res)
            for d, (t, td) in fields.items():
                tt, dd = t[r, q] + rng.normal(1.0, 0.8), td[r, q] + rng.normal(0.5, 1.0)
                if not np.isfinite(tt):
                    tt, dd = 33 + rng.normal(0, 1), 24 + rng.normal(0, 1)
                dd = min(dd, tt)
                rh = rh_from_dewpoint(tt, dd)
                rows.append({"station": st, "time": d + pd.Timedelta(hours=9), "t": tt, "td": dd,
                             "rh": rh, "tw": stull_wetbulb(tt, rh), "date": d, "city": city,
                             "LAT": lat, "LON": lon, "ELEV(M)": 100.0,
                             "STATION NAME": f"FAKE {city.upper()} {k}"})
    pd.DataFrame(rows).to_parquet(os.path.join(out, "stations_daily.parquet"), index=False)
    print("fake dataset written to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/heatnet_fake")
