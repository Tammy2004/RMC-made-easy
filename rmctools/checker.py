"""Pre-flight checks for an RMCProfile run: values inside the .dat, and
consistency between the .dat, the .rmc6f and the data files.

check_run() returns a list of Issue(level, message). Levels:
  error   - the run will fail, stall, or silently do the wrong thing
  warning - probably a mistake; the GUI asks you to confirm
  info    - worth knowing
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

from .datfile import DatFile
from .drfile import read_dr
from .rmc6f import Config, read_rmc6f


@dataclass
class Issue:
    level: str
    message: str

    def __str__(self):
        return f"[{self.level.upper()}] {self.message}"


def _nums(s):
    out = []
    for p in (s or "").split():
        try:
            out.append(float(p))
        except ValueError:
            pass
    return out


def check_run(dat_path, cfg_path=None, wall_time_min: float | None = None) -> list[Issue]:
    dat_path = pathlib.Path(dat_path)
    d = DatFile.read(dat_path)
    folder = dat_path.parent
    I: list[Issue] = []
    err = lambda m: I.append(Issue("error", m))
    warn = lambda m: I.append(Issue("warning", m))
    info = lambda m: I.append(Issue("info", m))

    # ---------------------------------------------------------- run length
    it = d.get_float("ITERATION_LIMIT")
    tl = d.get_float("TIME_LIMIT")
    if it is None and tl is None:
        err("Neither ITERATION_LIMIT nor TIME_LIMIT is set: the run has no stopping condition.")
    if it is not None and it <= 0:
        err(f"ITERATION_LIMIT = {it:g}: must be > 0 or the run does nothing / stalls.")
    if tl is not None and tl <= 0:
        err(f"TIME_LIMIT = {tl:g}: must be > 0.")
    if tl is not None and wall_time_min:
        first, later = (("TIME_LIMIT", "job wall time") if tl <= wall_time_min
                        else ("job wall time", "TIME_LIMIT"))
        info(f"TIME_LIMIT is {tl:g} min and the job wall time is {wall_time_min:g} min: "
             f"the run stops at the {first} (whichever is shorter happens first, as does "
             f"ITERATION_LIMIT if reached sooner); the {later} will not be reached.")
    for key in ("PRINT_PERIOD", "SAVE_PERIOD"):
        v = d.get_float(key)
        if v is not None and v <= 0:
            err(f"{key} = {v:g}: must be > 0.")
    pp = d.get_float("PRINT_PERIOD")
    if pp and it and pp > it:
        warn(f"PRINT_PERIOD ({pp:g}) > ITERATION_LIMIT ({it:g}): the .chi2 file will have almost no points.")
    title = (d.get("TITLE") or "").lower()
    if ("zero" in title or "forward" in title) and it and it > 0:
        info(f"TITLE says '{d.get('TITLE')}', but ITERATION_LIMIT = {it:g} so atoms will move. "
             "For a pure forward calculation use a very small limit.")

    # -------------------------------------------------------------- moves
    swaps = d.find("SWAP_PROBABILITY")
    for e in swaps:
        v = _nums(e.value)
        if not v or not (0 < v[0] <= 1):
            err(f"SWAP_PROBABILITY = '{e.value}': must be between 0 and 1.")
    mm = _nums(d.get("MAXIMUM_MOVES"))
    if any(x < 0 for x in mm):
        err("MAXIMUM_MOVES has a negative value.")
    if mm and all(x == 0 for x in mm) and not swaps:
        err("All MAXIMUM_MOVES are 0 and no SWAP block: no move can ever be made.")

    # --------------------------------------------------- configuration file
    atoms = (d.get("ATOMS") or "").split()
    cfg: Config | None = None
    cfg_path = pathlib.Path(cfg_path) if cfg_path else folder / (dat_path.stem + ".rmc6f")
    if not cfg_path.exists():
        err(f"Configuration '{cfg_path.name}' not found. RMCProfile looks for <stem>.rmc6f "
            f"with the same stem as the .dat ('{dat_path.stem}').")
    else:
        try:
            cfg = read_rmc6f(cfg_path)
        except Exception as exc:
            err(f"Cannot read {cfg_path.name}: {exc}")
    if cfg is not None:
        if atoms and atoms != cfg.labels:
            err(f"ATOMS in .dat is {atoms} but {cfg_path.name} has {cfg.labels} (order matters).")
        T = len(cfg.labels)
        if mm and len(mm) != T:
            err(f"MAXIMUM_MOVES has {len(mm)} values; need one per atom type ({T}).")
        md = _nums(d.get("MINIMUM_DISTANCES"))
        npair = T * (T + 1) // 2
        if md and len(md) != npair:
            err(f"MINIMUM_DISTANCES has {len(md)} values; need {npair} for {T} atom types.")
        a = cfg.lattice_parameter[0]
        nn = a / np.sqrt(2)  # fcc nearest neighbour
        if md and max(md) > nn:
            warn(f"A MINIMUM_DISTANCE ({max(md):g} Å) exceeds the FCC nearest-neighbour "
                 f"distance ({nn:.3f} Å): the starting structure already violates it.")
        for e in swaps:
            pass
        sa = _nums(d.get("SWAP_ATOMS", "SWAP"))
        if sa and any(not (1 <= x <= T) for x in sa):
            err(f"SWAP_ATOMS {sa} refers to an atom type outside 1..{T}.")
        nd = d.get_float("NUMBER_DENSITY")
        if nd and abs(nd - cfg.number_density) / cfg.number_density > 0.01:
            warn(f"NUMBER_DENSITY {nd:g} differs from the box's {cfg.number_density:.6f} Å⁻³.")
        off = cfg.grid_offsets().max()
        if off > 0.35:
            warn(f"Some atoms are {off:.2f} half-cells from a lattice site; WC/Clapp "
                 "site assignment may fail or be wrong for this configuration.")

    # ------------------------------------------------------------ data sets
    dr_step = d.get_float("R_SPACING")
    blocks = d.data_blocks()
    if not blocks:
        warn("No *_DATA block: nothing to fit.")
    for b in blocks:
        k = b["keys"]
        name = k.get("FILENAME")
        tag = f"{b['kind']} {b['index']}"
        if not name:
            err(f"{tag}: no FILENAME.")
            continue
        p = folder / name
        if not p.exists():
            err(f"{tag}: data file '{name}' not found next to the .dat.")
            continue
        w = _nums(k.get("WEIGHT"))
        if w and w[0] <= 0:
            err(f"{tag}: WEIGHT = {w[0]:g}; must be > 0.")
        for key in ("RESOLUTION_CORRECTION", "BROADENING_CORRECTION"):
            v = _nums(k.get(key))
            if v and v[0] < 0:
                err(f"{tag}: {key} = {v[0]:g}; must be ≥ 0.")
        if "REAL_SPACE" not in b["kind"]:
            continue
        try:
            r, y, n_decl, title = read_dr(p)
        except Exception as exc:
            err(f"{tag}: cannot read '{name}': {exc}")
            continue
        if n_decl != len(r):
            err(f"{tag}: '{name}' says {n_decl} points on line 1 but has {len(r)}.")
        if "POLARIS" in title.upper() or "MINT" in title.upper():
            info(f"{tag}: '{name}' title describes an experimental file ('{title[:60]}…'); "
                 "if this is synthetic data the title is misleading.")
        step = np.median(np.diff(r))
        if dr_step and abs(step - dr_step) > 1e-6:
            warn(f"{tag}: data spacing {step:g} Å ≠ R_SPACING {dr_step:g} Å.")
        sp = int(_nums(k.get("START_POINT"))[0]) if _nums(k.get("START_POINT")) else 1
        ep_vals = _nums(k.get("END_POINT"))
        ep = int(ep_vals[0]) if ep_vals else len(r)
        if not (1 <= sp < ep):
            err(f"{tag}: START_POINT {sp} must be ≥ 1 and below END_POINT {ep}.")
        if ep > len(r):
            err(f"{tag}: END_POINT {ep} is beyond the {len(r)} points in '{name}'.")
        elif cfg is not None:
            r_end = r[ep - 1]
            if r_end > cfg.half_box + 1e-6:
                last_ok = int(np.searchsorted(r, cfg.half_box, side="right"))
                warn(f"{tag}: END_POINT {ep} is r = {r_end:g} Å, beyond half the box "
                     f"({cfg.half_box:g} Å). RMCProfile only calculates to the half box, so "
                     f"points past {last_ok} are fitted against nothing useful. "
                     f"Use END_POINT :: {last_ok}.")
    return I


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "No problems found."
    order = {"error": 0, "warning": 1, "info": 2}
    return "\n".join(str(i) for i in sorted(issues, key=lambda i: order[i.level]))
