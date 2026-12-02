"""Seeds, checkpoints that survive 12-hour session limits, and metrics."""
from __future__ import annotations

import glob
import os
import random

import numpy as np


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val, history):
    import torch
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "epoch": epoch, "best_val": best_val, "history": history}, tmp)
    os.replace(tmp, path)   # atomic: a killed session never leaves a half-written file


def load_checkpoint(search_dirs, model, optimizer=None, scheduler=None, name="last.pt"):
    """Look for `name` in each dir (e.g. /kaggle/working, a previous run's output dataset)."""
    import torch
    for d in search_dirs:
        for path in glob.glob(os.path.join(d, "**", name), recursive=True):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            if optimizer is not None and ck.get("optimizer"):
                optimizer.load_state_dict(ck["optimizer"])
            if scheduler is not None and ck.get("scheduler"):
                scheduler.load_state_dict(ck["scheduler"])
            print(f"Resumed from {path} (epoch {ck['epoch']})")
            return ck["epoch"] + 1, ck["best_val"], ck["history"]
    return 0, float("inf"), []


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    e = y_pred[ok] - y_true[ok]
    return {"n": int(ok.sum()), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mae": float(np.mean(np.abs(e))), "bias": float(np.mean(e))}


def exceedance_f1(y_true, y_pred, threshold):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    t, p = y_true[ok] >= threshold, y_pred[ok] >= threshold
    tp, fp, fn = np.sum(t & p), np.sum(~t & p), np.sum(t & ~p)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"threshold": threshold, "events": int(t.sum()), "precision": float(precision),
            "recall": float(recall), "f1": float(f1)}


def paired_bootstrap_rmse(y_true, pred_a, pred_b, n_boot=10000, seed=0):
    """95% CI of RMSE(a) - RMSE(b). Negative and CI below 0 -> model a is better."""
    rng = np.random.default_rng(seed)
    y, a, b = map(np.asarray, (y_true, pred_a, pred_b))
    ok = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y, a, b = y[ok], a[ok], b[ok]
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    diff = (np.sqrt(((a[idx] - y[idx]) ** 2).mean(1)) - np.sqrt(((b[idx] - y[idx]) ** 2).mean(1)))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"mean_diff": float(diff.mean()), "ci95": (float(lo), float(hi)),
            "p_a_not_better": float((diff >= 0).mean())}
