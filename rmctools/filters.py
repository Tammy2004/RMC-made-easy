"""Degradation filters for synthetic targets.

Two kinds:
  * structure filter  - gaussian_displacement(): thermal-like disorder in the
    configuration itself (what RMCProfile's gaussdist / data2config -Uiso do),
    applied BEFORE the PDF is calculated, so peaks get a physical width.
  * data filters      - act on a calculated D(r) curve (r, y) to mimic
    instrument / processing effects. Each takes and returns numpy arrays.

Definitions follow the RMCProfile 6.7.9 manual where it gives one:
  RESOLUTION_CORRECTION  : damping exp(-r * x)                     (manual 4.1)
  BROADENING_CORRECTION  : Gaussian width sigma(r) = Qbroad * r    (manual eq. F.1)
  CONVOLVE :: Qmax        : finite-Q termination (sinc) ripples     (manual 4.1)
Lorch, offset, scale and noise are not RMCProfile keywords; they are applied
here to the target data only.

Every filter is deterministic except noise(), which takes a seed so a sweep
is reproducible.
"""
from __future__ import annotations

import numpy as np

from .rmc6f import Config


# ---------------------------------------------------------- structure filter
def gaussian_displacement(cfg: Config, uiso, seed: int | None = None) -> Config:
    """Displace every atom by an independent Gaussian with variance Uiso (Å²)
    per Cartesian axis. uiso: one number, or {label: Uiso} per element.
    Uncorrelated (gaussdist's optional 'correlated motion' of bonded atoms is
    not reproduced). Orthogonal cells only."""
    rng = np.random.default_rng(seed)
    if isinstance(uiso, dict):
        u = np.array([uiso[lab] for lab in cfg.labels])[cfg.types]
    else:
        u = np.full(cfg.n_atoms, float(uiso))
    sigma = np.sqrt(u)[:, None]                              # Å
    shift = rng.normal(size=(cfg.n_atoms, 3)) * sigma / np.asarray(cfg.cell[:3])
    frac = np.mod(cfg.frac + shift, 1.0)
    return Config(cfg.labels, cfg.counts, cfg.supercell, cfg.cell, cfg.types.copy(),
                  frac, cfg.ref.copy(), dict(cfg.header), None)


# ------------------------------------------------------------- data filters
def resolution_damping(r, y, x: float):
    """RMCProfile RESOLUTION_CORRECTION: multiply the whole curve by exp(-r*x)."""
    return y * np.exp(-r * x)


def resolution_damping_pdfgui(r, y, qdamp: float):
    """PDFgui-style Qdamp: multiply by exp(-(r*Qdamp)^2 / 2)."""
    return y * np.exp(-0.5 * (r * qdamp) ** 2)


def _baseline(r, y, r_fit_max: float = 2.0):
    """Linear baseline through the origin fitted below the first peak."""
    m = (r > 0) & (r < r_fit_max)
    slope = np.sum(r[m] * y[m]) / np.sum(r[m] ** 2) if m.any() else 0.0
    return slope * r


def broadening(r, y, qbroad: float, r_fit_max: float = 2.0):
    """RMCProfile BROADENING_CORRECTION: Gaussian smoothing with
    sigma(r) = qbroad * r (manual eq. F.1). Width below one bin is ignored,
    as RMCProfile does. The linear baseline is removed, smoothed signal
    re-added to it, so the baseline is not distorted."""
    dr = r[1] - r[0]
    base = _baseline(r, y, r_fit_max)
    s = y - base
    out = s.copy()
    sig = qbroad * r
    for i in np.flatnonzero(sig > dr):
        w = np.exp(-0.5 * ((r - r[i]) / sig[i]) ** 2)
        out[i] = np.sum(w * s) / np.sum(w)
    return base + out


def _window_convolve(r, y, qmax: float, lorch: bool):
    """Apply a Q-space window W(Q) (box, or Lorch) up to qmax as an r-space
    convolution of the odd-extended curve with w(r) = (1/pi) ∫0^qmax W cos(Qr) dQ.
    A linear baseline passes through unchanged (W(0) = 1)."""
    dr = r[1] - r[0]
    n = len(r)
    k = np.arange(-n + 1, n) * dr
    q = np.linspace(0, qmax, 2049)
    W = np.sinc(q / qmax) if lorch else np.ones_like(q)       # np.sinc(x)=sin(pi x)/(pi x)
    kern = np.trapezoid(W[None, :] * np.cos(np.outer(k, q)), q, axis=1) / np.pi * dr
    # odd extension about r=0 (D(r) is odd), plus padding with the linear trend
    full_r = np.concatenate([-r[::-1], [0.0], r])
    full_y = np.concatenate([-y[::-1], [0.0], y])
    conv = np.convolve(full_y, kern, mode="same")
    out = conv[n + 1:]
    # convolution near the top of the range sees missing data: correct edge with
    # the same convolution applied to the baseline alone
    base = _baseline(r, y)
    full_b = np.concatenate([-base[::-1], [0.0], base])
    edge = np.convolve(full_b, kern, mode="same")[n + 1:] - base
    return out - edge


def termination(r, y, qmax: float):
    """Finite-Q termination ripples (box window to qmax), like CONVOLVE :: qmax."""
    return _window_convolve(r, y, qmax, lorch=False)


def lorch(r, y, qmax: float):
    """Lorch-modified transform to qmax: broader peaks, damped ripples."""
    return _window_convolve(r, y, qmax, lorch=True)


def offset(r, y, c: float):
    return y + c


def scale(r, y, s: float):
    return y * s


def noise(r, y, sigma: float, seed: int | None = None, relative: bool = False):
    """Gaussian noise: sigma absolute, or relative to |y| if relative=True."""
    rng = np.random.default_rng(seed)
    sd = sigma * np.abs(y) if relative else sigma
    return y + rng.normal(size=len(y)) * sd


DATA_FILTERS = {
    "resolution": resolution_damping,
    "qdamp_pdfgui": resolution_damping_pdfgui,
    "qbroad": broadening,
    "termination": termination,
    "lorch": lorch,
    "offset": offset,
    "scale": scale,
    "noise": noise,
}

# Order matters: physical broadening/damping first, Fourier effects, then
# systematic offsets/scale, then noise last.
DEFAULT_ORDER = ["qbroad", "resolution", "qdamp_pdfgui", "termination", "lorch",
                 "scale", "offset", "noise"]


def apply(r, y, settings: dict, seed: int | None = None):
    """settings like {"resolution": 0.02, "lorch": 25.0, "noise": 0.05}.
    Filters with value None/0 (except scale=1) are skipped."""
    y = np.asarray(y, float).copy()
    for name in DEFAULT_ORDER:
        if name not in settings:
            continue
        v = settings[name]
        if v is None or (name != "scale" and v == 0) or (name == "scale" and v == 1):
            continue
        f = DATA_FILTERS[name]
        y = f(r, y, v, seed=seed) if name == "noise" else f(r, y, v)
    unknown = set(settings) - set(DATA_FILTERS)
    if unknown:
        raise KeyError(f"unknown filters {sorted(unknown)}; known: {sorted(DATA_FILTERS)}")
    return y
