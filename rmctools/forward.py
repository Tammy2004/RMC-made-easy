"""Forward calculation: the PDF of a configuration, computed by RMCProfile
itself through a NEUTRON_REAL_SPACE_DUMMY_DATA block.

Tested with RMCProfile 6.7.9 on Windows: with the dummy block as the ONLY data
block, RMCProfile writes <stem>_PDF1_Dummy.csv (columns: r (Ang), PDF (RMC_Dummy)).
With a real data block present as well, no dummy file is written, so this
function removes the real blocks. A 32 000-atom box takes about 2 minutes.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import pandas as pd

from .datfile import DatFile
from .env import explain_exit, find_program
from .rmc6f import read_rmc6f

DUMMY = """NEUTRON_REAL_SPACE_DUMMY_DATA ::
> DATA_TYPE :: {kind}
> RMIN :: {rmin:g}
> RMAX :: {rmax:g}
"""


def read_dummy_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, header=0, sep=r"\s*,\s*", engine="python").iloc[:, :2]
    df.columns = ["r", "calc"]
    return df.astype(float)


def _strip_blocks(lines, suffix="_DATA"):
    out, skip = [], False
    for ln in lines:
        s = ln.strip()
        head = s.split("::")[0].strip().upper()
        if not s.startswith(">") and head.endswith(suffix):
            skip = True
            continue
        if skip and (s.startswith(">") or not s):
            continue
        skip = False
        out.append(ln)
    return out


def make_dat(base_dat, rmax: float, rmin: float = 0.01, kind: str = "D(r)",
             iterations: int = 1, resolution: float = 0.0, broadening: float = 0.0) -> DatFile:
    d = DatFile.read(base_dat)
    lines = _strip_blocks(d.lines)
    block = DUMMY.format(kind=kind, rmin=rmin, rmax=rmax)
    if resolution:
        block += f"> RESOLUTION_CORRECTION :: {resolution:g}\n"
    if broadening:
        block += f"> BROADENING_CORRECTION :: {broadening:g}\n"
    i = next((k for k, ln in enumerate(lines) if ln.strip().upper().startswith("FLAGS")), len(lines))
    d.lines = lines[:i] + block.rstrip("\n").split("\n") + [""] + lines[i:]
    d.set("ITERATION_LIMIT", iterations)
    if d.find("TIME_LIMIT"):
        d.set("TIME_LIMIT", 60)
    if d.find("PRINT_PERIOD"):
        d.set("PRINT_PERIOD", max(1, iterations))
    return d


def calculate(cfg_path, base_dat, env=None, exe="rmcprofile", rmax=None,
              resolution=0.0, broadening=0.0, keep_dir=None, timeout=7200) -> pd.DataFrame:
    """Run RMCProfile once on cfg_path and return its calculated D(r).
    rmax defaults to half the box. resolution/broadening are applied by
    RMCProfile itself (same definitions it uses when fitting)."""
    cfg_path = pathlib.Path(cfg_path)
    cfg = read_rmc6f(cfg_path)
    rmax = rmax or cfg.half_box
    stem = "forward"
    tmp = pathlib.Path(keep_dir) if keep_dir else pathlib.Path(tempfile.mkdtemp(prefix="rmc_fwd_"))
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, tmp / f"{stem}.rmc6f")
    make_dat(base_dat, rmax, resolution=resolution, broadening=broadening).write(tmp / f"{stem}.dat")
    p = subprocess.run([find_program(exe, env), stem], cwd=tmp, env=env, text=True,
                       capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout)
    (tmp / "screen_output.txt").write_text(p.stdout + p.stderr)
    out = tmp / f"{stem}_PDF1_Dummy.csv"
    if not out.exists():
        raise RuntimeError(f"RMCProfile finished with exit code {p.returncode} "
                           f"{explain_exit(p.returncode)} but wrote no {out.name}.\n\n"
                           + (p.stdout + p.stderr)[-2500:])
    df = read_dummy_csv(out)
    if not keep_dir:
        shutil.rmtree(tmp, ignore_errors=True)
    return df
