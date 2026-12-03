"""

* Pre-run checks for an RMCProfile run: values inside the .dat, and
* consistency between the .dat, the .rmc6f and the data files.

check_run() returns a list of Issue(level, message). 

Levels:
  * error   - the run will fail, stall, or silently do the wrong thing
  * warning - probably a mistake; the GUI asks you to confirm
  * info    - worth knowing

"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np

from .datfile import DatFile
from .drfile import fix_dr_count, inspect_dr
from .rmc6f import Config, read_rmc6f


@dataclass
class Issue:
    level: str
    message: str
    fix: dict | None = None      # set when apply_fix() can repair it automatically

    def __str__(self):
        return f"[{self.level.upper()}] {self.message}"


def _n(x) -> str:
    """1000000 rather than 1e+06 for whole numbers."""
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


def _nums(s):
    out = []
    for p in (s or "").split():
        try:
            out.append(float(p))
        except ValueError:
            pass
    return out

# * Checks .dat file for validity of parameters and warns user

def check_run(dat_path, cfg_path=None, wall_time_min: float | None = None) -> list[Issue]:
    dat_path = pathlib.Path(dat_path)
    d = DatFile.read(dat_path)
    folder = dat_path.parent
    I: list[Issue] = []
    err = lambda m, fix=None: I.append(Issue("error", m, fix))
    warn = lambda m, fix=None: I.append(Issue("warning", m, fix))
    info = lambda m: I.append(Issue("info", m))

    # ---------------------------------------------------------- run length
    it = d.get_float("ITERATION_LIMIT")
    tl = d.get_float("TIME_LIMIT")
    if it is None and tl is None:
        err("Neither ITERATION_LIMIT nor TIME_LIMIT is set: the run has no stopping condition.")
    if it is not None and it <= 0:
        err(f"ITERATION_LIMIT = {_n(it)}: must be > 0 or the run does nothing / stalls.")
    if tl is not None and tl <= 0:
        err(f"TIME_LIMIT = {_n(tl)}: must be > 0.")
    if tl is not None and wall_time_min:
        first, later = (("TIME_LIMIT", "job wall time") if tl <= wall_time_min
                        else ("job wall time", "TIME_LIMIT"))
        info(f"TIME_LIMIT is {_n(tl)} min and the job wall time is {_n(wall_time_min)} min: "
             f"the run stops at the {first} (whichever is shorter happens first, as does "
             f"ITERATION_LIMIT if reached sooner); the {later} will not be reached.")
    for key in ("PRINT_PERIOD", "SAVE_PERIOD"):
        v = d.get_float(key)
        if v is not None and v <= 0:
            err(f"{key} = {v:g}: must be > 0.")
    pp = d.get_float("PRINT_PERIOD")
    if pp and it and pp > it:
        warn(f"PRINT_PERIOD ({_n(pp)}) > ITERATION_LIMIT ({_n(it)}): the .chi2 file will have almost no points.")
    title = (d.get("TITLE") or "").lower()
    if ("zero" in title or "forward" in title) and it and it > 0:
        info(f"TITLE says '{d.get('TITLE')}', but ITERATION_LIMIT = {_n(it)} so atoms will move. "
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

    # Parses every block of data such as SWAP, NEUTRON DATA, XRAY DATA, etc.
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
        D = inspect_dr(p)
        r, n_rows, n_decl, title = D["r"], D["n_rows"], D["n_declared"], D["title"]
        fix_count = {"kind": "dr_count", "file": str(p)}
        if D["bad_lines"]:
            shown = "; ".join(f"line {n}: '{t[:40]}'" for n, t in D["bad_lines"][:6])
            more = f" (and {len(D['bad_lines']) - 6} more)" if len(D["bad_lines"]) > 6 else ""
            err(f"{tag}: '{name}' has {len(D['bad_lines'])} line(s) that are not two numbers "
                f"(r, value): {shown}{more}. RMCProfile will stop or misread the data there.")
        if D["blank_lines"]:
            warn(f"{tag}: '{name}' has {D['blank_lines']} blank line(s) between data rows.", fix_count)
        if n_rows == 0:
            err(f"{tag}: '{name}' contains no data rows.")
            continue
        if n_decl is None:
            err(f"{tag}: line 1 of '{name}' should be the number of points; "
                f"the file has {n_rows} data rows.", fix_count)
        elif n_decl != n_rows:
            err(f"{tag}: line 1 of '{name}' says {n_decl} points but the file has "
                f"{n_rows} data rows.", fix_count)
        if not D["r_sorted"]:
            err(f"{tag}: r values in '{name}' are not strictly increasing.")
        if D["uneven"]:
            warn(f"{tag}: r spacing in '{name}' is not constant.")
        if "POLARIS" in title.upper() or "MINT" in title.upper():
            info(f"{tag}: '{name}' title describes an experimental file ('{title[:60]}…'); "
                 "if this is synthetic data the title is misleading.")
        step = D["step"]
        if dr_step and abs(step - dr_step) > 1e-6:
            warn(f"{tag}: data spacing {step:g} Å ≠ R_SPACING {dr_step:g} Å.")
        sp_vals = _nums(k.get("START_POINT"))
        sp = int(sp_vals[0]) if sp_vals else 1
        ep_vals = _nums(k.get("END_POINT"))
        ep = int(ep_vals[0]) if ep_vals else n_rows
        if not (1 <= sp < ep):
            err(f"{tag}: START_POINT {sp} must be ≥ 1 and below END_POINT {ep}.")
        limit = n_rows
        if cfg is not None:
            limit = min(n_rows, int(np.searchsorted(r, cfg.half_box + 1e-9, side="right")))
        fix_end = {"kind": "end_point", "block_line": b["line_no"], "value": limit}
        if ep > n_rows:
            err(f"{tag}: END_POINT {ep} is beyond the {n_rows} data rows in '{name}'. "
                f"Use END_POINT :: {limit}.", fix_end)
        elif cfg is not None and r[ep - 1] > cfg.half_box + 1e-6:
            warn(f"{tag}: END_POINT {ep} is r = {r[ep - 1]:g} Å, beyond half the box "
                 f"({cfg.half_box:g} Å). RMCProfile only calculates to the half box, so "
                 f"points past {limit} are fitted against nothing useful. "
                 f"Use END_POINT :: {limit}.", fix_end)
        if 1 <= sp <= n_rows and 1 <= ep <= n_rows and sp < ep:
            ok = "matches" if n_decl == n_rows else "does NOT match"
            info(f"{tag}: '{name}' has {n_rows} data rows (line 1 says {n_decl}: {ok}), "
                 f"r = {r[0]:g}–{r[-1]:g} Å in steps of {step:g} Å. The .dat fits points "
                 f"{sp}–{ep} (r = {r[sp - 1]:g}–{r[ep - 1]:g} Å, {ep - sp + 1} points).")
    return I


def describe_fix(fix: dict) -> str:
    if fix["kind"] == "dr_count":
        return (f"rewrite line 1 of {pathlib.Path(fix['file']).name} with the real row count "
                "and remove blank lines")
    if fix["kind"] == "end_point":
        return f"set END_POINT :: {fix['value']} in the .dat"
    return fix["kind"]


def apply_fix(fix: dict, dat_path) -> str:
    """Repair one fixable issue in place. Returns what was done."""
    if fix["kind"] == "dr_count":
        n = fix_dr_count(fix["file"])
        return f"{pathlib.Path(fix['file']).name}: line 1 set to {n}"
    if fix["kind"] == "end_point":
        d = DatFile.read(dat_path)
        # the END_POINT belonging to this data block (the first one after its header line)
        ents = [e for e in d.entries() if e.line_no > fix["block_line"]]
        target = None
        for e in ents:
            if e.section is None:
                break
            if e.key.upper() == "END_POINT":
                target = e
                break
        if target is None:
            raise KeyError("no END_POINT line in that data block")
        d.lines[target.line_no] = d.lines[target.line_no].split("::")[0] + f":: {fix['value']}"
        d.write(dat_path)
        if DatFile.read(dat_path).lines[target.line_no].split("::")[1].strip() != str(fix["value"]):
            raise RuntimeError("END_POINT did not save correctly")
        return f"{pathlib.Path(dat_path).name}: END_POINT set to {fix['value']}"
    raise ValueError(f"unknown fix {fix['kind']}")


def format_report(issues: list[Issue]) -> str:
    if not issues:
        return "No problems found."
    order = {"error": 0, "warning": 1, "info": 2}
    return "\n".join(str(i) for i in sorted(issues, key=lambda i: order[i.level]))
