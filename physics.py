"""Humid-heat physics: relative humidity, wet-bulb temperature, physics-consistency loss.

Every function works on NumPy arrays AND PyTorch tensors, so the same formula is used
for building targets (NumPy) and inside the training loss (PyTorch, differentiable).
Temperatures are in degrees Celsius, relative humidity in percent (0-100).
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # Colab data notebook does not need torch
    torch = None


def _is_torch(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _lib(x):
    return torch if _is_torch(x) else np


def kelvin_to_celsius(x):
    return x - 273.15


def rh_from_dewpoint(t_c, td_c):
    """Relative humidity (%) from air temperature and dewpoint (deg C).

    Magnus formula with Alduchov & Eskridge (1996) constants. Clipped to [0, 100].
    """
    xp = _lib(t_c)
    a, b = 17.625, 243.04
    rh = 100.0 * xp.exp(a * td_c / (b + td_c) - a * t_c / (b + t_c))
    return xp.clip(rh, 0.0, 100.0)


def stull_wetbulb(t_c, rh):
    """Wet-bulb temperature (deg C) from air temperature (deg C) and RH (%).

    Stull (2011), J. Appl. Meteor. Climatol. 50, 2267-2269.
    Valid for RH 5-99 % and T -20 to 50 deg C (error about +/-0.3 deg C there);
    RH is clipped to that range so gradients stay finite.
    """
    xp = _lib(t_c)
    rh = xp.clip(rh, 5.0, 99.0)
    return (
        t_c * xp.arctan(0.151977 * xp.sqrt(rh + 8.313659))
        + xp.arctan(t_c + rh)
        - xp.arctan(rh - 1.676331)
        + 0.00391838 * rh ** 1.5 * xp.arctan(0.023101 * rh)
        - 4.686035
    )


def wetbulb_from_dewpoint(t_c, td_c):
    return stull_wetbulb(t_c, rh_from_dewpoint(t_c, td_c))


# ----------------------------------------------------------------------------------
# Losses (PyTorch only)
# ----------------------------------------------------------------------------------

def physics_loss(t_hat, rh_hat, tw_hat, mask=None):
    """Psychrometric-consistency penalty (thesis Loss section, term L_phys).

    1. predicted Tw must equal Stull(predicted T, predicted RH)
    2. Tw can never exceed T
    3. RH must stay inside [0, 100]
    All inputs: tensors of shape (B, H, W) in deg C / %. mask: 1 = valid pixel.
    """
    relu = torch.nn.functional.relu
    consistency = (tw_hat - stull_wetbulb(t_hat, rh_hat)).abs()
    tw_above_t = relu(tw_hat - t_hat)
    rh_range = relu(-rh_hat) + relu(rh_hat - 100.0)
    per_pixel = consistency + tw_above_t + 0.1 * rh_range
    if mask is None:
        return per_pixel.mean()
    return (per_pixel * mask).sum() / mask.sum().clamp_min(1.0)


def extreme_weights(tw_true, threshold=28.0, softness=1.0, alpha=4.0):
    """w = 1 + alpha * sigmoid((Tw - threshold) / softness)  (thesis term L_data)."""
    return 1.0 + alpha * torch.sigmoid((tw_true - threshold) / softness)


def weighted_mse(pred, target, weights, mask):
    """Masked, weighted MSE. pred/target/weights/mask: (B, H, W)."""
    err = weights * (pred - target) ** 2 * mask
    return err.sum() / (weights * mask).sum().clamp_min(1.0)
