# HeatNet-India: starter code

Starter code for the thesis *Physics-informed diffusion downscaling and forecasting of humid heat (wet-bulb temperature) in Indian cities*.
It covers the first two months of the plan: getting the data, the station baselines and the Stage A U-Net with the physics loss.

## The one rule that avoids confusion

| Where | Job | Why |
|---|---|---|
| **GitHub** | Holds **all code** (this folder). | One copy of the code. Both platforms `git clone` it, so they always run the same version. |
| **Google Colab** | **Makes data** (notebook 01). CPU only. | Earth Engine sign-in and Google Drive work most smoothly in Colab. |
| **Kaggle** | **Trains models** (notebooks 02, 03, and later ones). | Steady ~30 GPU-hours/week, and runs continue in the background. |
| **Kaggle Dataset** | The **bridge**: notebook 01 uploads the data there and the Kaggle notebooks read it. | You never copy files by hand. |

You edit code in **one** place (GitHub, or locally then `git push`). Colab and Kaggle only *run* it.
You run Colab only when you need new data, usually once at the start. After that you work on Kaggle almost entirely.

```
            git push                      git clone                     git clone
 your laptop ───────►  GitHub repo  ◄──────────────── Colab   ◄────────────── Kaggle
                                                        │                          ▲
                                     01: download data  │   kaggle datasets create │ "Add Input"
                                                        └──────► Kaggle Dataset ───┘
```

## Folder layout

```
heatnet/                     shared Python package (used by every notebook)
  physics.py                 RH, Stull wet-bulb, physics loss, extreme weights   <- thesis Loss section
  cities.py                  cities, years, months, train/val/test years         <- edit settings here
  gee.py                     Earth Engine download helpers (Colab)
  isd.py                     NOAA station data: find, download, parse, quality control
  data.py                    read GeoTIFF stacks, Stage A dataset
  models.py                  U-Net with FiLM conditioning (Stage A)
  train_utils.py             seeds, resumable checkpoints, metrics, bootstrap test
notebooks/
  01_colab_download_data.ipynb        COLAB  (CPU)  download everything, upload to Kaggle
  02_kaggle_station_baselines.ipynb   KAGGLE (CPU)  ERA5 interpolation vs XGBoost at stations
  03_kaggle_stageA_unet.ipynb         KAGGLE (GPU)  U-Net + physics loss, India-wide
tests/test_core.py           unit tests: physics formulas, parser, model, metrics
tools/make_fake_data.py      tiny fake dataset in the real format, for testing
tools/run_notebook_code.py   runs a notebook's code from the terminal
tools/build_notebooks.py     regenerates the notebooks (optional)
```

## Step by step

### Step 0 · Accounts (one time, all free)
1. **GitHub** account.
2. **Google Cloud project registered for Earth Engine**, noncommercial: <https://code.earthengine.google.com/register>. Choose the Community tier and **do not attach a billing account**.
3. **Kaggle** account. Verify your phone number (needed for GPU and Internet). Go to *Settings → API → Create New Token*, which downloads `kaggle.json` with your username and key.

### Step 1 · Put the code on GitHub
Create a repository named `heatnet-india` and upload this whole folder (on the website: *Add file → Upload files*, or `git push`).
Then, in **all three notebooks**, change `REPO_URL` in the setup cell to your repository URL.
A **private** repository also works: use `https://<username>:<token>@github.com/<username>/heatnet-india.git`, with a GitHub fine-grained token that has read-only access. Store the token in Colab or Kaggle Secrets, not in the notebook.

### Step 2 · Colab: download the data (notebook 01)
1. Open <https://colab.research.google.com> → *File → Upload notebook* → `01_colab_download_data.ipynb`.
2. Click 🔑 *Secrets* and add `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. Set `GEE_PROJECT` in the third code cell.
4. *Runtime → Run all*. The run takes roughly one to two hours. Downloads are saved to Google Drive, so if Colab disconnects, run all again and it continues where it stopped.
5. The last cell uploads everything to a **private** Kaggle dataset `heatnet-india-data`.

### Step 3 · Kaggle: station baselines (notebook 02)
1. Kaggle → *Code → New Notebook → File → Import Notebook* → `02_kaggle_station_baselines.ipynb`.
2. Right panel: *Add Input* → your `heatnet-india-data`, set **Internet On**, Accelerator **None**.
3. Run all. Output: `baseline_results.csv`. This is your first results table for the thesis.

### Step 4 · Kaggle GPU: Stage A U-Net (notebook 03)
1. Import `03_kaggle_stageA_unet.ipynb`, add the same input, set **GPU T4 x2** (or P100) and **Internet On**.
2. Run the first cell or two interactively to check that it starts. Then use *Save Version → Save & Run All* to train in the background.
3. **Ablation:** after the first run, set `LAMBDA_PHYS = 0.0` and `RUN_NAME = "stageA_phys0_seed0"`, then run again. Compare `violation_rate` and `rmse_Tw` in the two `test_results.csv` files. Repeat with seeds 1 and 2 to get error bars.
4. **Continuing past 12 hours:** add the previous version's *Output* as an input and run again. It finds `<RUN_NAME>_last.pt` and resumes.

### Testing without real data
```bash
pip install -r requirements.txt
python -m pytest -q tests                                     # 11 tests
python tools/make_fake_data.py /tmp/heatnet_fake              # fake data, same format
HEATNET_REPO=. HEATNET_DATA=/tmp/heatnet_fake HEATNET_OUT=/tmp/out \
HEATNET_EPOCHS=2 HEATNET_SAMPLES=64 HEATNET_BATCH=8 \
python tools/run_notebook_code.py notebooks/03_kaggle_stageA_unet.ipynb
```
Results on fake data mean nothing. This only checks that the code runs.

## What the starter covers, and what comes next

| Thesis part | Status |
|---|---|
| Data pipeline (ERA5-Land, MODIS LST, S2, buildings, DEM, NOAA stations) | ✅ notebook 01 |
| Station baselines + leave-station-out / leave-city-out + bootstrap | ✅ notebook 02 |
| Stage A U-Net + physics loss + extreme weighting, India-wide pre-training | ✅ notebook 03 |
| Module 1: masked-autoencoder gap-filling of MODIS LST | next (uses the `*_modis_lst_day_*.tif` files already downloaded) |
| Stage A at 100 m with city layers and station anchoring | next |
| Stage B: residual diffusion (EDM) on top of Stage A | next (start from NVIDIA PhysicsNeMo's CorrDiff) |
| Conformal calibration at held-out stations | next |
| Module 3: foundation-model forecast + bias correction | later |

## Notes and known limits
- **IMD station data** is free for students (with an ID card and a guide's letter) through the IMD Data Supply Portal. Request it in week 1; it can be added later as extra test stations.
- **Earth Engine download limit:** if a download fails with a size error, it was too large. Reduce `HALF_WIDTH_DEG` in `heatnet/cities.py`, or split the request.
- ERA5-Land is land-only: ocean pixels are empty and are masked out of every loss.
- All station times are UTC; 09 UTC = 14:30 IST.
- Results from fake data must never appear in the thesis.
