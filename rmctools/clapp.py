"""Clapp configurations (CC) and enhancement factors (port of Clapp_v3_gam_p3.py).

The classification logic is kept exactly as in the original; changes are:
  * no input() prompts; data tables passed in or found next to the package
  * an atom with a missing neighbour site no longer crashes the run — it is
    excluded and counted (Result.n_skipped)
  * results come back as DataFrames; tables are written tab-separated
FCC only (as the original).
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .rmc6f import Config

DATA_DIR = pathlib.Path(__file__).parent / "data"

# Neighbour order matters: it defines the 12-digit number looked up in
# Clapp_dict_new.txt. Same order as fcc_nn_pos() in the original script.
FCC_NN = np.array([
    [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1],
    [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
    [-1, 0, 1], [0, -1, 1], [1, 0, 1], [0, 1, 1],
])
CC_MIN, CC_MAX = -57, 87


@dataclass
class ClappResult:
    labels: list[str]
    splits: list[tuple[list[str], list[str]]]   # (group A, group B) for each binary split
    per_atom: pd.DataFrame                       # x y z type full_config cc_split1 …
    ef: dict[int, pd.DataFrame]                  # split index -> table indexed by CC
    n_skipped: int


def _load_tables(dict_path=None, occ_path=None):
    d = np.loadtxt(dict_path or DATA_DIR / "Clapp_dict_new.txt", dtype=np.int64)
    o = np.loadtxt(occ_path or DATA_DIR / "binomial_occ_new.txt", dtype=np.int64)
    clapp = np.zeros(d[:, 0].max() + 1, np.int64)
    clapp[d[:, 0]] = d[:, 1]
    return clapp, o


def _digits(num: int, base: int, comp: int) -> list[int]:
    out = []
    while num > 0:
        out.insert(0, num % base)
        num //= base
    return [0] * (comp - len(out)) + out


def calculate(cfg: Config, dict_path=None, occ_path=None) -> ClappResult:
    clapp, occ = _load_tables(dict_path, occ_path)
    T = len(cfg.labels)
    n = 2 * np.asarray(cfg.supercell)
    g = cfg.grid() # every atom is put on an integer grid in units of half a lattice parameter
    lut = -np.ones(tuple(n), np.int64) # lookup table to hold the index of the atom at that lattice point in the grid; -1 means no atom is present.
    lut[g[:, 0], g[:, 1], g[:, 2]] = np.arange(cfg.n_atoms)
    nb = np.mod(g[:, None, :] + FCC_NN[None], n)
    idx = lut[nb[..., 0], nb[..., 1], nb[..., 2]]          # (N, 12)
    ok = (idx >= 0).all(axis=1)
    centre = cfg.types
    nbt = np.where(idx >= 0, cfg.types[np.clip(idx, 0, None)], -1)

    # full multicomponent configuration number (base T, 12 digits)
    powers = T ** np.arange(11, -1, -1)
    full = np.where(ok, (np.clip(nbt, 0, None) * powers).sum(1), -1)

    # binary splits m1 = 1 .. 2^T-2: red[t] = which side type t is on
    reds = [_digits(m1, 2, T) for m1 in range(1, 2 ** T - 1)]
    bit_powers = 2 ** np.arange(11, -1, -1)
    per_split = []
    for red in reds:
        r = np.asarray(red)
        num = (r[np.clip(nbt, 0, None)] * bit_powers).sum(1)
        val = clapp[num]
        per_split.append(np.where(r[centre] == 0, val, -val))
    A = np.stack(per_split, 1)                              # (N, 2^T-2)
    n_cond = (2 ** T - 2) // 2
    L = A.shape[1]
    cc = np.empty((cfg.n_atoms, n_cond), np.int64)
    for m2 in range(n_cond):
        cc[:, m2] = np.where(A[:, m2] <= -58, A[:, L - 1 - m2], A[:, m2])
    if ok.any():
        bad = cc[ok]
        if bad.min() < CC_MIN or bad.max() > CC_MAX:
            raise ValueError("Clapp number outside -57..87: check the dictionary files")

    splits = []
    for m2 in range(n_cond):
        red = reds[m2]
        splits.append(([cfg.labels[t] for t in range(T) if red[t] == 0],
                       [cfg.labels[t] for t in range(T) if red[t] == 1]))

    per_atom = pd.DataFrame({
        "X": cfg.frac[:, 0], "Y": cfg.frac[:, 1], "Z": cfg.frac[:, 2],
        "At": centre, f"{T}C": full,
        **{f"{T}_{m + 1}C": np.where(ok, cc[:, m], np.nan) for m in range(n_cond)},
    })

    ef = {}
    ccs = np.arange(CC_MIN, CC_MAX + 1)
    for m2 in range(n_cond):
        red = np.asarray(reds[m2])
        side = red[centre]                                  # 0 = A-side, 1 = B-side centre
        c_ok, s_ok = cc[ok, m2], side[ok]
        nA = np.bincount(c_ok[s_ok == 0] - CC_MIN, minlength=len(ccs))
        nB = np.bincount(c_ok[s_ok == 1] - CC_MIN, minlength=len(ccs))
        ntot = nA + nB
        Na, Nb, Nt = nA.sum(), nB.sum(), ntot.sum()
        Xb = Nb / (Na + Nb)
        Xa = 1 - Xb
        k = np.zeros(len(ccs))
        mult = np.zeros(len(ccs))
        k[occ[:, 0] - CC_MIN] = occ[:, 2]
        mult[occ[:, 0] - CC_MIN] = occ[:, 1]
        pB = Xb ** (12 - k) * Xa ** k
        pA = Xb ** k * Xa ** (12 - k)
        pint = pB * Xb + pA * Xa
        pA, pB, pint = pA * mult, pB * mult, pint * mult
        expA, expB, expT = pA * Na, pB * Nb, pint * Nt
        sdA = np.sqrt(expA * (1 - pA))
        sdB = np.sqrt(expB * (1 - pB))
        sdT = np.sqrt(expT * (1 - pint))
        with np.errstate(divide="ignore", invalid="ignore"):
            efA = np.where(sdA > 0, (nA - expA) / sdA, 0.0)
            efB = np.where(sdB > 0, (nB - expB) / sdB, 0.0)
            efT = np.where(sdT > 0, (ntot - expT) / sdT, 0.0)
        ef[m2 + 1] = pd.DataFrame({"CC": ccs, "n_A": nA, "n_B": nB, "n_Tot": ntot,
                                   "EF_A": efA, "EF_B": efB, "EF_Tot": efT}).set_index("CC")
    return ClappResult(list(cfg.labels), splits, per_atom, ef, int((~ok).sum()))


def save(res: ClappResult, cfg: Config, folder=None) -> dict:
    folder = pathlib.Path(folder or (cfg.path.parent if cfg.path else "."))
    stem = cfg.stem
    p1 = folder / f"{stem}.clapp"
    res.per_atom.to_csv(p1, sep="\t", index=False, float_format="%.6f")
    T = len(res.labels)
    wide = pd.concat({f"{T}_{k}": v for k, v in res.ef.items()}, axis=1)
    wide.columns = [f"{a}{b}" for a, b in wide.columns]
    p2 = folder / f"{stem}_EF.clapp"
    with p2.open("w") as f:
        f.write(f"Enhancement Factor\nOriginal Filename: {cfg.path.name if cfg.path else ''}\n")
        for k, (ga, gb) in enumerate(res.splits, start=1):
            f.write(f"Split {k}: A = {'+'.join(ga)}  B = {'+'.join(gb)}\n")
        f.write(f"Atoms skipped (missing neighbour): {res.n_skipped}\n\n")
        wide.to_csv(f, sep="\t")
    return {"per_atom": p1, "ef": p2}


def plot_ef(res: ClappResult, split: int = 1, which: str = "Tot", ax=None):
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    t = res.ef[split]
    cols = {"Tot": ["EF_Tot"], "A": ["EF_A"], "B": ["EF_B"], "AB": ["EF_A", "EF_B"]}[which]
    for c in cols:
        ax.bar(t.index, t[c], label=c, alpha=0.8)
    for y in (3, -3):
        ax.axhline(y, color="k", ls="--", lw=1)
    ax.set_xlim(CC_MIN - 1, CC_MAX + 1)
    ax.set_xlabel("Clapp configuration")
    ax.set_ylabel("Enhancement factor (σ from random)")
    ga, gb = res.splits[split - 1]
    ax.set_title(f"{'+'.join(ga)} vs {'+'.join(gb)}")
    if len(cols) > 1:
        ax.legend()
    return ax.figure
