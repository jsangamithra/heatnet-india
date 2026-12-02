"""Run with:  python -m pytest -q tests"""
import numpy as np
import pandas as pd
import torch

from heatnet.data import SuperResDataset, sample_bilinear, targets_from_t_td
from heatnet.isd import daily_at_hour, parse_hourly
from heatnet.models import UNet
from heatnet.physics import physics_loss, rh_from_dewpoint, stull_wetbulb
from heatnet.train_utils import exceedance_f1, paired_bootstrap_rmse, regression_metrics


def test_stull_reference_value():
    # Stull (2011) worked example: T = 20 C, RH = 50 %  ->  Tw = 13.7 C
    assert abs(stull_wetbulb(20.0, 50.0) - 13.7) < 0.1


def test_rh_from_dewpoint():
    assert abs(rh_from_dewpoint(30.0, 30.0) - 100.0) < 1e-6
    assert 40 < rh_from_dewpoint(35.0, 20.0) < 45       # about 41-42 %


def test_numpy_and_torch_agree():
    t = np.array([25.0, 35.0, 42.0]); rh = np.array([80.0, 50.0, 20.0])
    a = stull_wetbulb(t, rh)
    b = stull_wetbulb(torch.tensor(t), torch.tensor(rh)).numpy()
    assert np.allclose(a, b, atol=1e-6)
    assert np.all(a < t)


def test_physics_loss_zero_for_consistent_fields():
    t = torch.full((2, 8, 8), 35.0); rh = torch.full((2, 8, 8), 60.0)
    tw = stull_wetbulb(t, rh)
    assert physics_loss(t, rh, tw).item() < 1e-5
    assert physics_loss(t, rh, tw + 3).item() > 2.5


def test_physics_loss_has_gradients():
    t = torch.full((1, 4, 4), 35.0, requires_grad=True)
    rh = torch.full((1, 4, 4), 60.0, requires_grad=True)
    tw = torch.full((1, 4, 4), 30.0, requires_grad=True)
    physics_loss(t, rh, tw).backward()
    assert all(torch.isfinite(g).all() for g in (t.grad, rh.grad, tw.grad))


SAMPLE_ISD = '''"STATION","DATE","SOURCE","TMP","DEW"
"42182099999","2024-05-20T08:30:00","4","+0430,1","+0120,1"
"42182099999","2024-05-20T09:00:00","4","+0445,1","+0110,1"
"42182099999","2024-05-20T12:00:00","4","+9999,9","+0100,1"
"42182099999","2024-05-21T09:00:00","4","+0410,2","+0150,1"
"42182099999","2024-05-22T09:30:00","4","+0400,1","+0250,1"
'''


def test_isd_parse_and_daily():
    df = parse_hourly(SAMPLE_ISD)
    assert len(df) == 3                         # missing and suspect (qc=2) rows dropped
    assert abs(df.iloc[1]["t"] - 44.5) < 1e-6
    daily = daily_at_hour(df, utc_hour=9, tolerance_min=40)
    assert len(daily) == 2                      # 20 May (09:00) and 22 May (09:30)
    assert daily.iloc[0]["t"] == 44.5


def test_unet_shapes_and_identity_start():
    model = UNet(in_ch=7)
    x = torch.randn(2, 7, 64, 64) * 5 + 25
    cond = torch.randn(2, 2)
    y = model(x, cond)
    assert y.shape == (2, 3, 64, 64)
    assert torch.allclose(y, x[:, :3])          # zero-initialised head copies the coarse input


def test_superres_dataset():
    rng = np.random.default_rng(0)
    n, h, w = 10, 100, 90
    t = 30 + 5 * rng.standard_normal((n, h, w))
    td = t - 10 - 3 * np.abs(rng.standard_normal((n, h, w)))
    era5 = np.stack([t, td], 1).astype("float32")
    era5[:, :, :10, :] = np.nan                 # an "ocean" strip
    static = {"elevation": rng.uniform(0, 500, (h, w)), "land": np.ones((h, w))}
    static["land"][:10] = 0
    dates = pd.date_range("2020-03-01", periods=n)
    ds = SuperResDataset(era5, dates, static, years=[2020], crop=64, samples_per_epoch=5)
    x, y, m = ds[0]
    assert x.shape == (7, 64, 64) and y.shape == (3, 64, 64) and m.shape == (64, 64)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()


def test_metrics_and_bootstrap():
    y = np.array([25, 27, 29, 31, 30.0])
    good, bad = y + 0.1, y + 2.0
    assert regression_metrics(y, good)["rmse"] < regression_metrics(y, bad)["rmse"]
    assert exceedance_f1(y, good, 28)["f1"] == 1.0
    res = paired_bootstrap_rmse(np.tile(y, 20), np.tile(good, 20), np.tile(bad, 20), n_boot=500)
    assert res["ci95"][1] < 0


def test_bilinear_sampling():
    from rasterio.transform import from_origin
    grid = np.arange(16, dtype=float).reshape(4, 4)
    tr = from_origin(70.0, 30.0, 1.0, 1.0)      # west, north, xres, yres
    assert abs(sample_bilinear(grid, tr, lat=28.5, lon=71.5) - grid[1, 1]) < 1e-9
    assert np.isnan(sample_bilinear(grid, tr, lat=10, lon=10))


def test_targets():
    out = targets_from_t_td(np.array([[40.0]]), np.array([[20.0]]))
    assert out.shape == (3, 1, 1) and out[2, 0, 0] < 40
