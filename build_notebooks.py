"""Builds the three notebooks in notebooks/ from the cell sources below.

Edit the sources here (or edit the .ipynb files directly in Colab/Kaggle) and run:
    python tools/build_notebooks.py
"""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "notebooks")

SETUP_REPO = r'''
import os, subprocess, sys

# >>> EDIT THIS ONCE: your GitHub repository that holds this project <<<
REPO_URL = "https://github.com/YOUR-GITHUB-USERNAME/heatnet-india.git"

REPO_DIR = os.environ.get("HEATNET_REPO", "/content/heatnet-india" if os.path.exists("/content")
                          else "/kaggle/working/heatnet-india")
if not os.path.exists(os.path.join(REPO_DIR, "heatnet")):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only"], check=False)
sys.path.insert(0, REPO_DIR)
print("Code loaded from", REPO_DIR)
'''


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


# =====================================================================================
# 01  COLAB: download all data, then upload it to Kaggle as a private dataset
# =====================================================================================
nb1 = [
    md("""
# 01 · Data download (run in **Google Colab**)

This notebook makes the data. It needs **no GPU**: keep *Runtime → Change runtime type → CPU*.

What it does, top to bottom:

1. Connects to Google Earth Engine and Google Drive.
2. Downloads ERA5-Land (all India, daily at 14:30 IST), static layers, city layers at 100 m and MODIS land-surface temperature.
3. Finds and downloads NOAA weather-station data (the ground truth).
4. Uploads everything to Kaggle as **one private dataset**, which the Kaggle training notebooks read.

Every download is skipped if the file already exists in Drive, so if Colab disconnects, just **run all cells again**: it continues where it stopped.

**Before the first run**
- Create a Google Cloud project and register it for noncommercial Earth Engine use: https://code.earthengine.google.com/register
- In Colab, open the 🔑 *Secrets* panel (left sidebar) and add `KAGGLE_USERNAME` and `KAGGLE_KEY` (from kaggle.com → Settings → API → Create New Token).
"""),
    code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "earthengine-api", "rasterio",
                "kaggle", "pyarrow"], check=True)
"""),
    code(SETUP_REPO),
    code("""
# >>> EDIT THESE <<<
GEE_PROJECT = "your-earth-engine-cloud-project-id"
KAGGLE_DATASET_SLUG = "heatnet-india-data"       # becomes kaggle.com/datasets/<you>/heatnet-india-data

from google.colab import drive
drive.mount("/content/drive")
DATA_DIR = "/content/drive/MyDrive/heatnet_data"
os.makedirs(DATA_DIR, exist_ok=True)

import ee
ee.Authenticate()
ee.Initialize(project=GEE_PROJECT)
print("Earth Engine ready")
"""),
    md("## 1 · ERA5-Land over India (coarse weather, about 9 km)\n72 files (9 years × 4 months × 2 half-months). Expect about 20–40 minutes."),
    code("""
import json
from heatnet import cities as C
from heatnet import gee

era_dir = DATA_DIR   # flat folder: Kaggle keeps files exactly as uploaded
transform, dims = gee.india_grid(C.INDIA_BOX, C.ERA5_RES_DEG)

for year in C.YEARS:
    for month in C.MONTHS:
        for half in (0, 1):
            path = os.path.join(era_dir, f"era5land_{year}_{month:02d}_{half}.tif")
            if os.path.exists(path):
                continue
            img = gee.era5_land_halfmonth(year, month, half, C.LOCAL_PEAK_UTC_HOUR)
            names = img.bandNames().getInfo()
            gee.download_image(img, path, crs="EPSG:4326", crs_transform=transform, dimensions=dims)
            with open(path + ".bands.json", "w") as f:
                json.dump(names, f)
            print("saved", os.path.basename(path), len(names), "bands")

static = gee.india_static(C.INDIA_BOX, C.ERA5_RES_DEG)
p = os.path.join(era_dir, "india_static.tif")
gee.download_image(static, p, crs="EPSG:4326", crs_transform=transform, dimensions=dims)
json.dump(static.bandNames().getInfo(), open(p + ".bands.json", "w"))
print("ERA5-Land done")
"""),
    md("## 2 · City layers at 100 m (elevation, land cover, NDVI, NDBI, buildings)"),
    code("""
city_dir = DATA_DIR
static_img = gee.city_static_100m()
static_names = static_img.bandNames().getInfo()

for name in C.CITIES:
    b = C.city_bbox(name)
    crs = C.utm_epsg(C.CITIES[name]["lon"], C.CITIES[name]["lat"])
    path = os.path.join(city_dir, f"{name}_static100m.tif")
    gee.download_image(static_img, path, region=gee._region(b), crs=crs, scale=100)
    json.dump(static_names, open(path + ".bands.json", "w"))
    print("saved", name, crs)
"""),
    md("## 3 · MODIS land-surface temperature, 1 km, one file per city and year\nCloudy pixels are left empty on purpose: Module 1 will learn to fill them."),
    code("""
for name in C.CITIES:
    b = C.city_bbox(name)
    crs = C.utm_epsg(C.CITIES[name]["lon"], C.CITIES[name]["lat"])
    for year in C.YEARS:
        path = os.path.join(city_dir, f"{name}_modis_lst_day_{year}.tif")
        if os.path.exists(path):
            continue
        img = gee.modis_lst_year(year, C.MONTHS, "Day")
        names = img.bandNames().getInfo()
        gee.download_image(img, path, region=gee._region(b), crs=crs, scale=1000)
        json.dump(names, open(path + ".bands.json", "w"))
    print("MODIS done for", name)
"""),
    md("## 4 · Weather stations (NOAA ISD): the ground truth"),
    code("""
import io, requests, pandas as pd
from heatnet import isd

session = requests.Session()
history = pd.read_csv(io.StringIO(session.get(isd.HISTORY_URL, timeout=120).text))

meta, daily = [], []
for name in C.CITIES:
    found = isd.find_stations(history, C.city_bbox(name))
    found["city"] = name
    meta.append(found)
    for st in found["station"]:
        for year in C.YEARS:
            text = isd.download_station_year(session, st, year)
            if text is None:
                continue
            hourly = isd.parse_hourly(text)
            hourly = hourly[hourly["time"].dt.month.isin(C.MONTHS)]
            if len(hourly):
                d = isd.daily_at_hour(hourly, C.LOCAL_PEAK_UTC_HOUR)
                d["city"] = name
                daily.append(d)
    print(name, "stations found:", len(found))

meta = pd.concat(meta, ignore_index=True)
daily = pd.concat(daily, ignore_index=True)
daily["time"] = daily["time"].dt.tz_convert(None)
daily = daily.merge(meta[["station", "LAT", "LON", "ELEV(M)", "STATION NAME"]], on="station")
daily.to_parquet(os.path.join(DATA_DIR, "stations_daily.parquet"), index=False)
meta.to_csv(os.path.join(DATA_DIR, "stations_meta.csv"), index=False)

summary = daily.groupby(["city", "station"]).size().rename("days").reset_index()
print(summary.to_string())
print("Stations with >= 300 good days:", (summary["days"] >= 300).sum())
"""),
    md("## 5 · Quick visual check"),
    code("""
import matplotlib.pyplot as plt
from heatnet.data import read_tif
from heatnet.physics import kelvin_to_celsius

arr, names, tr = read_tif(os.path.join(era_dir, "era5land_2024_05_1.tif"))
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(kelvin_to_celsius(arr[0]), extent=[tr.c, tr.c + tr.a * arr.shape[2],
               tr.f + tr.e * arr.shape[1], tr.f], cmap="inferno")
ax.scatter(meta["LON"], meta["LAT"], s=12, c="cyan", label="stations")
ax.set_title(names[0]); ax.legend(); plt.colorbar(im, label="T2m (°C)")
plt.show()
"""),
    md("## 6 · Upload everything to Kaggle (private dataset)\nFirst run creates the dataset; later runs add a new version."),
    code("""
from google.colab import userdata
os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")

meta_json = {"title": "HeatNet India data", "id": f"{os.environ['KAGGLE_USERNAME']}/{KAGGLE_DATASET_SLUG}",
             "licenses": [{"name": "other"}]}
json.dump(meta_json, open(os.path.join(DATA_DIR, "dataset-metadata.json"), "w"))

res = subprocess.run(["kaggle", "datasets", "create", "-p", DATA_DIR], capture_output=True, text=True)
if res.returncode != 0 or "already" in (res.stdout + res.stderr).lower():
    res = subprocess.run(["kaggle", "datasets", "version", "-m", "update", "-p", DATA_DIR],
                         capture_output=True, text=True)
print(res.stdout, res.stderr)
print("Done. Open kaggle.com/datasets and check it finished processing before training.")
"""),
]

# =====================================================================================
# 02  KAGGLE: baselines at weather stations (month 1 result)
# =====================================================================================
FIND_DATA = r'''
import glob

def find_data_dir():
    if os.environ.get("HEATNET_DATA"):
        return os.environ["HEATNET_DATA"]
    hits = glob.glob("/kaggle/input/**/stations_daily.parquet", recursive=True)
    if not hits:
        raise FileNotFoundError("Add your 'heatnet-india-data' dataset: right panel -> Add Input")
    return os.path.dirname(hits[0])

DATA_DIR = find_data_dir()
OUT_DIR = os.environ.get("HEATNET_OUT", "/kaggle/working")
os.makedirs(OUT_DIR, exist_ok=True)

def find(pattern):
    hits = sorted(glob.glob(os.path.join(DATA_DIR, "**", pattern), recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits
print("Data:", DATA_DIR)
'''

nb2 = [
    md("""
# 02 · Baselines at weather stations (run in **Kaggle**)

**Settings (right panel):** Accelerator **None** (CPU is enough) · Internet **On** · *Add Input* → your `heatnet-india-data` dataset.

This is your **month-1 result**: how well can coarse ERA5-Land, and a gradient-boosted model using fine-scale features, predict the wet-bulb temperature that weather stations actually measured?

Two validation splits, as in the thesis plan: **leave stations out** and **leave one city out**.
"""),
    code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rasterio"], check=False)
"""),
    code(SETUP_REPO),
    code(FIND_DATA),
    code("""
import json, re
import numpy as np, pandas as pd
from pyproj import Transformer
from rasterio.transform import rowcol
from heatnet import cities as C
from heatnet.data import load_era5_stack, read_tif, sample_bilinear
from heatnet.physics import rh_from_dewpoint, stull_wetbulb

stations = pd.read_parquet(find("stations_daily.parquet")[0]).rename(
    columns={"ELEV(M)": "station_elev", "STATION NAME": "station_name"})
stations["date"] = pd.to_datetime(stations["date"])
era5, era_dates, era_tr = load_era5_stack(os.path.dirname(find("era5land_*.tif")[0]))
date_index = {d: i for i, d in enumerate(era_dates)}
print(stations.shape, era5.shape)
"""),
    md("## Build one row per station-day: coarse weather + fine features + measured truth"),
    code("""
static_cache, modis_cache = {}, {}

def city_static(city):
    if city not in static_cache:
        arr, names, tr = read_tif(find(f"{city}_static100m.tif")[0])
        crs = C.utm_epsg(C.CITIES[city]["lon"], C.CITIES[city]["lat"])
        static_cache[city] = (arr, names, tr, Transformer.from_crs("EPSG:4326", crs, always_xy=True))
    return static_cache[city]

def city_modis(city, year):
    key = (city, year)
    if key not in modis_cache:
        hits = glob.glob(os.path.join(DATA_DIR, "**", f"{city}_modis_lst_day_{year}.tif"), recursive=True)
        if not hits:
            modis_cache[key] = None
        else:
            arr, names, tr = read_tif(hits[0])
            dates = [pd.Timestamp(n[:10].replace("_", "-")) for n in names]
            modis_cache[key] = (arr, {d: i for i, d in enumerate(dates)}, tr)
    return modis_cache[key]

rows = []
for r in stations.itertuples():
    i = date_index.get(r.date)
    if i is None:
        continue
    t_c = sample_bilinear(era5[i, 0], era_tr, r.LAT, r.LON)
    td_c = sample_bilinear(era5[i, 1], era_tr, r.LAT, r.LON)
    arr, names, tr, to_utm = city_static(r.city)
    x, y = to_utm.transform(r.LON, r.LAT)
    rr, cc = rowcol(tr, x, y)
    feats = {n: (arr[k, rr, cc] if 0 <= rr < arr.shape[1] and 0 <= cc < arr.shape[2] else np.nan)
             for k, n in enumerate(names)}
    lst = np.nan
    m = city_modis(r.city, r.date.year)
    if m is not None and r.date in m[1]:
        marr, mdates, mtr = m
        mr, mc = rowcol(mtr, x, y)
        if 0 <= mr < marr.shape[1] and 0 <= mc < marr.shape[2]:
            lst = marr[mdates[r.date], mr, mc] - 273.15
    rows.append({"station": r.station, "city": r.city, "date": r.date, "tw_obs": r.tw,
                 "t_obs": r.t, "era_t": t_c, "era_td": td_c, "lst_day": lst,
                 "doy": r.date.dayofyear, "station_elev": r.station_elev, **feats})

df = pd.DataFrame(rows).dropna(subset=["era_t", "era_td", "tw_obs"])
df["era_rh"] = rh_from_dewpoint(df["era_t"].values, np.minimum(df["era_td"].values, df["era_t"].values))
df["era_tw"] = stull_wetbulb(df["era_t"].values, df["era_rh"].values)
df.to_parquet(os.path.join(OUT_DIR, "station_table.parquet"), index=False)
print(df.shape); df.head()
"""),
    md("## Baseline 1 · ERA5-Land interpolated to the station (no learning)"),
    code("""
from heatnet.train_utils import regression_metrics, exceedance_f1, paired_bootstrap_rmse

def report(name, y, p):
    out = {"model": name, **regression_metrics(y, p)}
    for th in (28, 30):
        out[f"f1_tw{th}"] = exceedance_f1(y, p, th)["f1"]
    return out

results = [report("ERA5-Land bilinear", df["tw_obs"], df["era_tw"])]
pd.DataFrame(results)
"""),
    md("## Baseline 2 · XGBoost with fine-scale features\nThe model predicts the **error** of ERA5-Land at the station (a residual), using land cover, vegetation, buildings, elevation and land-surface temperature."),
    code("""
from sklearn.model_selection import GroupKFold
import xgboost as xgb

FEATURES = ["era_t", "era_td", "era_rh", "era_tw", "lst_day", "doy", "elevation", "landcover",
            "ndvi", "ndbi", "built_fraction", "building_height"]
FEATURES = [f for f in FEATURES if f in df.columns]
X, y = df[FEATURES], df["tw_obs"] - df["era_tw"]

def cv_predict(groups, n_splits):
    pred = np.full(len(df), np.nan)
    for tr_idx, te_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model = xgb.XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.03,
                                 subsample=0.8, colsample_bytree=0.8, random_state=0)
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        pred[te_idx] = df["era_tw"].values[te_idx] + model.predict(X.iloc[te_idx])
    return pred, model

n_st = df["station"].nunique()
df["xgb_loso"], _ = cv_predict(df["station"], n_splits=min(5, n_st))
df["xgb_loco"], last_model = cv_predict(df["city"], n_splits=df["city"].nunique())

results += [report("XGBoost (leave stations out)", df["tw_obs"], df["xgb_loso"]),
            report("XGBoost (leave one city out)", df["tw_obs"], df["xgb_loco"])]
res = pd.DataFrame(results)
res.to_csv(os.path.join(OUT_DIR, "baseline_results.csv"), index=False)
res
"""),
    md("## Is the improvement real? Paired bootstrap on RMSE"),
    code("""
for col in ("xgb_loso", "xgb_loco"):
    print(col, paired_bootstrap_rmse(df["tw_obs"], df[col], df["era_tw"], n_boot=5000))
"""),
    md("## Results per city and the most useful features"),
    code("""
import matplotlib.pyplot as plt
per_city = df.groupby("city").apply(lambda g: pd.Series({
    "n": len(g),
    "rmse_era5": regression_metrics(g["tw_obs"], g["era_tw"])["rmse"],
    "rmse_xgb_loco": regression_metrics(g["tw_obs"], g["xgb_loco"])["rmse"]}))
print(per_city.round(2))

imp = pd.Series(last_model.feature_importances_, index=FEATURES).sort_values()
imp.plot.barh(figsize=(5, 4), title="XGBoost feature importance (gain)"); plt.tight_layout(); plt.show()
"""),
]

# =====================================================================================
# 03  KAGGLE (GPU): Stage A U-Net with physics loss
# =====================================================================================
nb3 = [
    md("""
# 03 · Stage A U-Net with physics-informed loss (run in **Kaggle, GPU**)

**Settings:** Accelerator **GPU T4 x2** or **P100** · Internet **On** · *Add Input* → `heatnet-india-data`.

Task: sharpen ERA5-Land that has been coarsened 3× (about 27 km) back to its native ~9 km, over all of India. This teaches the model how heat and humidity vary with terrain and coastlines, and tests the **physics loss** and **extreme weighting** before the harder 100 m step.

**Long runs:** use *Save Version → Save & Run All* so it trains in the background. A checkpoint is saved every epoch. To continue after the 12-hour limit, add the previous version's *Output* as an input and run again: it resumes automatically.

**Ablation:** run once with `LAMBDA_PHYS = 0.1` and once with `LAMBDA_PHYS = 0.0` (change `RUN_NAME`). Compare the physics-violation numbers at the end.
"""),
    code("""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rasterio"], check=False)
"""),
    code(SETUP_REPO),
    code(FIND_DATA),
    code("""
# ---------------- experiment settings ----------------
RUN_NAME = "stageA_phys0.1_seed0"
LAMBDA_PHYS = 0.1
EXTREME_ALPHA = 4.0          # 0 disables extreme weighting (another ablation)
SEED = 0
EPOCHS = int(os.environ.get("HEATNET_EPOCHS", 40))
SAMPLES_PER_EPOCH = int(os.environ.get("HEATNET_SAMPLES", 4000))
BATCH = int(os.environ.get("HEATNET_BATCH", 32))
CROP = 64
LR = 2e-4
TIME_BUDGET_H = 11.0         # stop cleanly before Kaggle's 12-hour limit
# ------------------------------------------------------
import time, json
import numpy as np, pandas as pd, torch
from heatnet import cities as C
from heatnet.data import SuperResDataset, load_era5_stack, read_tif
from heatnet.models import UNet
from heatnet.physics import extreme_weights, physics_loss, weighted_mse
from heatnet.train_utils import load_checkpoint, save_checkpoint, set_seed

set_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

era5, dates, tr = load_era5_stack(os.path.dirname(find("era5land_*.tif")[0]))
s_arr, s_names, _ = read_tif(find("india_static.tif")[0])
static = {n: s_arr[i] for i, n in enumerate(s_names)}
print("ERA5 stack", era5.shape, dates.min().date(), "to", dates.max().date())
"""),
    code("""
train_ds = SuperResDataset(era5, dates, static, C.TRAIN_YEARS, crop=CROP,
                           samples_per_epoch=SAMPLES_PER_EPOCH, seed=SEED)
val_ds = SuperResDataset(era5, dates, static, C.VAL_YEARS, crop=CROP, samples_per_epoch=400, seed=123)
test_ds = SuperResDataset(era5, dates, static, C.TEST_YEARS, crop=CROP, samples_per_epoch=800, seed=456)

# fixed validation/test samples, so every epoch and every run is scored on the same crops
val_set = [val_ds[i] for i in range(len(val_ds))]
test_set = [test_ds[i] for i in range(len(test_ds))]

def seed_worker(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)   # new crops each epoch

NUM_WORKERS = int(os.environ.get("HEATNET_WORKERS", 2))
loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH, num_workers=NUM_WORKERS,
                                     worker_init_fn=seed_worker if NUM_WORKERS else None)

model = UNet(in_ch=7, base=48).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
use_amp = device == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
print("parameters:", sum(p.numel() for p in model.parameters()) / 1e6, "M")

ck_dir = os.path.join(OUT_DIR, RUN_NAME)
os.makedirs(ck_dir, exist_ok=True)
start_epoch, best_val, history = load_checkpoint([ck_dir, "/kaggle/input"], model, opt, sched,
                                                 name=f"{RUN_NAME}_last.pt")
"""),
    code("""
SCALE = torch.tensor([6.0, 25.0, 5.0], device=device).view(1, 3, 1, 1)   # T, RH, Tw

def compute_loss(pred, y, m):
    w = extreme_weights(y[:, 2], alpha=EXTREME_ALPHA) if EXTREME_ALPHA > 0 else torch.ones_like(m)
    data = sum(weighted_mse(pred[:, k] / SCALE[0, k, 0, 0], y[:, k] / SCALE[0, k, 0, 0], w, m)
               for k in range(3))
    phys = physics_loss(pred[:, 0], pred[:, 1], pred[:, 2], m)
    return data + LAMBDA_PHYS * phys, data.detach(), phys.detach()

@torch.no_grad()
def evaluate(samples, batch=32):
    model.eval()
    sq = np.zeros(3); sq_base = np.zeros(3); n = 0; viol = 0; viol_n = 0
    for i in range(0, len(samples), batch):
        x, y, m = (torch.stack(t).to(device) for t in zip(*samples[i:i + batch]))
        with torch.autocast("cuda", enabled=use_amp):
            p = model(x, x[:, 5:7, 0, 0]).float()
        mm = m[:, None]
        sq += (((p - y) ** 2) * mm).sum((0, 2, 3)).cpu().numpy()
        sq_base += (((x[:, :3] - y) ** 2) * mm).sum((0, 2, 3)).cpu().numpy()
        n += m.sum().item()
        viol += (((p[:, 2] > p[:, 0] + 0.05) | (p[:, 1] < 0) | (p[:, 1] > 100)) * m).sum().item()
        viol_n += m.sum().item()
    model.train()
    rmse, rmse_base = np.sqrt(sq / n), np.sqrt(sq_base / n)
    return {"rmse_T": rmse[0], "rmse_RH": rmse[1], "rmse_Tw": rmse[2],
            "base_rmse_T": rmse_base[0], "base_rmse_RH": rmse_base[1], "base_rmse_Tw": rmse_base[2],
            "violation_rate": viol / max(viol_n, 1)}
"""),
    code("""
t0 = time.time()
for epoch in range(start_epoch, EPOCHS):
    losses = []
    for x, y, m in loader:
        x, y, m = x.to(device), y.to(device), m.to(device)
        with torch.autocast("cuda", enabled=use_amp):
            pred = model(x, x[:, 5:7, 0, 0])
        loss, d, p = compute_loss(pred.float(), y, m)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        losses.append([loss.item(), d.item(), p.item()])
    sched.step()
    val = evaluate(val_set)
    l = np.mean(losses, 0)
    history.append({"epoch": epoch, "loss": l[0], "data": l[1], "phys": l[2], **val})
    print(f"epoch {epoch:3d} loss {l[0]:.4f} phys {l[2]:.4f} | val Tw RMSE {val['rmse_Tw']:.3f} "
          f"(bilinear {val['base_rmse_Tw']:.3f}) viol {val['violation_rate']:.4f}")
    if val["rmse_Tw"] < best_val:
        best_val = val["rmse_Tw"]
        torch.save(model.state_dict(), os.path.join(ck_dir, f"{RUN_NAME}_best.pt"))
    save_checkpoint(os.path.join(ck_dir, f"{RUN_NAME}_last.pt"), model, opt, sched, epoch, best_val, history)
    if (time.time() - t0) / 3600 > TIME_BUDGET_H:
        print("Time budget reached: stopping. Re-run with this output attached to resume.")
        break
"""),
    md("## Test-year results (2025, never seen in training)"),
    code("""
best_path = os.path.join(ck_dir, f"{RUN_NAME}_best.pt")
if os.path.exists(best_path):
    model.load_state_dict(torch.load(best_path, map_location=device))
test = evaluate(test_set)
test.update({"run": RUN_NAME, "lambda_phys": LAMBDA_PHYS, "extreme_alpha": EXTREME_ALPHA, "seed": SEED})
pd.DataFrame([test]).to_csv(os.path.join(ck_dir, "test_results.csv"), index=False)
pd.DataFrame(history).to_csv(os.path.join(ck_dir, "history.csv"), index=False)
pd.Series(test)
"""),
    code("""
import matplotlib.pyplot as plt
x, y, m = test_set[0]
with torch.no_grad():
    p = model(x[None].to(device), x[None, 5:7, 0, 0].to(device))[0].float().cpu()
mask = m.numpy() > 0
panels = [("coarse input Tw", x[2]), ("U-Net Tw", p[2]), ("truth Tw", y[2]), ("error", p[2] - y[2])]
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (title, img) in zip(axes, panels):
    img = np.where(mask, img.numpy(), np.nan)
    im = ax.imshow(img, cmap="RdBu_r" if title == "error" else "inferno")
    ax.set_title(title); ax.axis("off"); plt.colorbar(im, ax=ax, shrink=0.8)
plt.tight_layout(); plt.savefig(os.path.join(ck_dir, "example.png"), dpi=120); plt.show()
"""),
]


def write(cells, name):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                      "language_info": {"name": "python"}}
    os.makedirs(OUT, exist_ok=True)
    nbf.write(nb, os.path.join(OUT, name))
    print("wrote", name)


if __name__ == "__main__":
    write(nb1, "01_colab_download_data.ipynb")
    write(nb2, "02_kaggle_station_baselines.ipynb")
    write(nb3, "03_kaggle_stageA_unet.ipynb")
