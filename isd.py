"""NOAA Integrated Surface Database (ISD) station data: find stations, download, parse.

Ground truth for the thesis. Open data, no key needed:
  station list : https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv
  hourly data  : https://www.ncei.noaa.gov/data/global-hourly/access/{year}/{USAF}{WBAN}.csv
"""
from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd

from .physics import rh_from_dewpoint, stull_wetbulb

HISTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
HOURLY_URL = "https://www.ncei.noaa.gov/data/global-hourly/access/{year}/{station}.csv"

# ISD quality codes that passed checks (see ISD format document, section on QC codes)
GOOD_QC = {"0", "1", "4", "5", "9", "A", "C", "I", "M", "P", "R", "U"}


def find_stations(history: pd.DataFrame, bbox: dict, start="20170101") -> pd.DataFrame:
    """Stations inside a bbox that report on or after `start`."""
    h = history.copy()
    h = h.dropna(subset=["LAT", "LON"])
    inside = (
        h["LAT"].between(bbox["south"], bbox["north"])
        & h["LON"].between(bbox["west"], bbox["east"])
        & (h["END"].astype(str) >= start)
    )
    h = h[inside].copy()
    h["station"] = h["USAF"].astype(str).str.zfill(6) + h["WBAN"].astype(str).str.zfill(5)
    return h[["station", "STATION NAME", "LAT", "LON", "ELEV(M)", "BEGIN", "END"]]


def _parse_value(series: pd.Series, scale=10.0):
    """ISD fields look like '+0325,1' -> (32.5, '1'); '+9999' means missing."""
    parts = series.astype(str).str.split(",", n=1, expand=True)
    val = pd.to_numeric(parts[0], errors="coerce")
    qc = parts[1] if parts.shape[1] > 1 else pd.Series(["9"] * len(series), index=series.index)
    val = val.where(val.abs() < 9999) / scale
    val = val.where(qc.isin(GOOD_QC))
    return val


def parse_hourly(csv_text: str) -> pd.DataFrame:
    """Parse one ISD global-hourly CSV into time, t (C), td (C), rh (%), tw (C)."""
    df = pd.read_csv(io.StringIO(csv_text), usecols=["STATION", "DATE", "TMP", "DEW"],
                     dtype=str, low_memory=False)
    out = pd.DataFrame({
        "station": df["STATION"].str.zfill(11),
        "time": pd.to_datetime(df["DATE"], utc=True, errors="coerce"),
        "t": _parse_value(df["TMP"]),
        "td": _parse_value(df["DEW"]),
    })
    return quality_control(out)


def quality_control(df: pd.DataFrame) -> pd.DataFrame:
    """Physical range checks, then derived RH and Tw."""
    df = df.dropna(subset=["time", "t", "td"]).copy()
    ok = df["t"].between(-10, 52) & df["td"].between(-30, 35) & (df["td"] <= df["t"] + 0.5)
    df = df[ok]
    df["td"] = np.minimum(df["td"], df["t"])
    df["rh"] = rh_from_dewpoint(df["t"].to_numpy(), df["td"].to_numpy())
    df["tw"] = stull_wetbulb(df["t"].to_numpy(), df["rh"].to_numpy())
    return df.reset_index(drop=True)


def daily_at_hour(df: pd.DataFrame, utc_hour: int = 9, tolerance_min: int = 40) -> pd.DataFrame:
    """Keep, per station and day, the observation closest to `utc_hour` (within tolerance)."""
    df = df.copy()
    target = df["time"].dt.floor("D") + pd.Timedelta(hours=utc_hour)
    df["gap_min"] = (df["time"] - target).abs().dt.total_seconds() / 60
    df = df[df["gap_min"] <= tolerance_min]
    df = df.sort_values("gap_min").groupby(["station", df["time"].dt.date]).head(1)
    df["date"] = df["time"].dt.tz_convert(None).dt.normalize()
    return df.drop(columns=["gap_min"]).sort_values(["station", "date"]).reset_index(drop=True)


def download_station_year(session, station: str, year: int, retries: int = 3) -> str | None:
    url = HOURLY_URL.format(year=year, station=station)
    for attempt in range(retries):
        r = session.get(url, timeout=60)
        if r.status_code == 404:
            return None
        if r.ok:
            return r.text
        time.sleep(2 * (attempt + 1))
    return None
