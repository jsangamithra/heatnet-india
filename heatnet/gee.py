"""Google Earth Engine downloads (run in Colab only).

Uses Image.getDownloadURL, which returns a GeoTIFF directly. Each request must stay
under Earth Engine's download size limit, so stacks are split into half-months.
Missing pixels are written as NODATA (-9999).
"""
from __future__ import annotations

import calendar
import os
import time

import requests

NODATA = -9999

try:
    import ee
except ImportError:
    ee = None


def _region(b):
    return ee.Geometry.Rectangle([b["west"], b["south"], b["east"], b["north"]], None, False)


def download_image(image, path, *, region=None, crs=None, scale=None, crs_transform=None,
                   dimensions=None, retries=3):
    """Download one ee.Image to a GeoTIFF file. Skips the file if it already exists."""
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    params = {"format": "GEO_TIFF", "filePerBand": False}
    if region is not None:
        params["region"] = region
    if crs is not None:
        params["crs"] = crs
    if scale is not None:
        params["scale"] = scale
    if crs_transform is not None:
        params["crs_transform"] = crs_transform
    if dimensions is not None:
        params["dimensions"] = dimensions
    for attempt in range(retries):
        try:
            url = image.unmask(NODATA).toFloat().getDownloadURL(params)
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(r.content)
            return path
        except Exception as e:  # noqa: BLE001  (show the reason, then retry)
            print(f"  retry {attempt + 1}/{retries} for {os.path.basename(path)}: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {path}")


# ----------------------------------------------------------------------------------
# Coarse weather: ERA5-Land, all India, one image per day at a fixed UTC hour
# ----------------------------------------------------------------------------------

def era5_land_halfmonth(year, month, half, utc_hour):
    """T2m and dewpoint (Kelvin) at `utc_hour` for each day of a half-month, as bands."""
    last = calendar.monthrange(year, month)[1]
    d0, d1 = (1, 16) if half == 0 else (16, last + 1)
    start = ee.Date.fromYMD(year, month, d0)
    end = ee.Date.fromYMD(year, month, 1).advance(1, "month") if half == 1 \
        else ee.Date.fromYMD(year, month, d1)
    col = (ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
           .filterDate(start, end)
           .filter(ee.Filter.calendarRange(utc_hour, utc_hour, "hour"))
           .select(["temperature_2m", "dewpoint_temperature_2m"]))
    return col.toBands()   # band names: <YYYYMMDDTHH>_temperature_2m, ...


def india_grid(box, res):
    width = int(round((box["east"] - box["west"]) / res))
    height = int(round((box["north"] - box["south"]) / res))
    transform = [res, 0, box["west"], 0, -res, box["north"]]
    return transform, f"{width}x{height}"


def india_static(box, res):
    """Elevation (m) and land fraction on the coarse India grid."""
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().rename("elevation")
    first = (ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
             .filterDate("2020-01-01", "2020-01-02").first())
    land = first.select("temperature_2m").mask().rename("land")
    return dem.addBands(land)


# ----------------------------------------------------------------------------------
# Fine-scale city layers at 100 m
# ----------------------------------------------------------------------------------

def city_static_100m(year_for_s2=2023, buildings_year=2023):
    """Elevation, land cover, NDVI, NDBI, building presence and height (one image)."""
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").mosaic().rename("elevation")
    worldcover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("landcover")

    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterDate(f"{year_for_s2}-03-01", f"{year_for_s2}-06-01")
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
          .median())
    ndvi = s2.normalizedDifference(["B8", "B4"]).rename("ndvi")
    ndbi = s2.normalizedDifference(["B11", "B8"]).rename("ndbi")

    bld = (ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
           .filterDate(f"{buildings_year}-01-01", f"{buildings_year + 1}-01-01")
           .mosaic())
    built_fraction = bld.select("building_presence").gt(0.5).rename("built_fraction")
    built_height = bld.select("building_height").rename("building_height")

    return dem.addBands([worldcover, ndvi, ndbi, built_fraction, built_height])


def modis_lst_year(year, months, which="Day"):
    """MODIS Terra daily LST (Kelvin) for the given months of a year, one band per day.

    Only pixels with good quality (QC bits 0-1 == 0) are kept; others become NODATA.
    These cloud gaps are what Module 1 later learns to fill.
    """
    col = ee.ImageCollection("MODIS/061/MOD11A1").filterDate(f"{year}-01-01", f"{year + 1}-01-01") \
        .filter(ee.Filter.calendarRange(min(months), max(months), "month"))

    def good(img):
        qc = img.select(f"QC_{which}")
        lst = img.select(f"LST_{which}_1km").multiply(0.02)
        return lst.updateMask(qc.bitwiseAnd(3).eq(0)).rename("lst") \
            .set("system:time_start", img.get("system:time_start"))

    return col.map(good).toBands()
