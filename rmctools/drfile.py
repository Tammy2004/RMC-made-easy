"""Real-space data files (.dr / .gr) and RMCProfile PDF output (.csv)."""
from __future__ import annotations

import datetime
import pathlib

import numpy as np
import pandas as pd


def read_dr(path):
    """Returns (r, y, n_declared, title). Line 1 = point count, line 2 = title.
    Raises with the line numbers of any lines that aren't two numbers."""
    info = inspect_dr(path)
    if info["bad_lines"]:
        shown = ", ".join(f"line {n}: '{t[:30]}'" for n, t in info["bad_lines"][:5])
        raise ValueError(f"{len(info['bad_lines'])} line(s) are not 'r value' pairs ({shown})")
    if info["n_declared"] is None:
        raise ValueError("line 1 should be the number of points")
    return info["r"], info["y"], info["n_declared"], info["title"]


def inspect_dr(path) -> dict:
    """Read a .dr leniently and describe it, without failing on bad lines.

    Returns n_declared (line 1, or None), title, r, y, n_rows (data rows that
    parsed), bad_lines [(line number, text)], blank_lines (count inside the
    data), step (median spacing), uneven (True if spacing varies), r_sorted.
    """
    path = pathlib.Path(path)
    lines = path.read_text(errors="replace").splitlines()
    try:
        n_declared = int(lines[0].split()[0])
    except (IndexError, ValueError):
        n_declared = None
    title = lines[1].strip() if len(lines) > 1 else ""
    r, y, bad = [], [], []
    blanks = 0
    last_data = max((i for i, ln in enumerate(lines) if ln.strip()), default=0)
    for i, ln in enumerate(lines[2:], start=3):
        s = ln.strip()
        if not s:
            if i - 1 < last_data:
                blanks += 1
            continue
        parts = s.replace(",", " ").split()
        try:
            a, b = float(parts[0]), float(parts[1])
            if not (np.isfinite(a) and np.isfinite(b)):
                raise ValueError
            r.append(a)
            y.append(b)
        except (IndexError, ValueError):
            bad.append((i, s))
    r, y = np.asarray(r), np.asarray(y)
    d = np.diff(r) if len(r) > 1 else np.array([0.0])
    step = float(np.median(d)) if len(r) > 1 else 0.0
    return {"n_declared": n_declared, "title": title, "r": r, "y": y, "n_rows": len(r),
            "bad_lines": bad, "blank_lines": blanks, "step": step,
            "uneven": bool(len(r) > 2 and np.abs(d - step).max() > 1e-6 * max(1.0, abs(step))),
            "r_sorted": bool(np.all(d > 0))}


def fix_dr_count(path) -> int:
    """Rewrite line 1 with the real number of data rows and drop blank lines
    between data rows. Returns the number of rows."""
    path = pathlib.Path(path)
    info = inspect_dr(path)
    if info["bad_lines"]:
        raise ValueError("fix the unreadable lines first (see the check report)")
    lines = path.read_text(errors="replace").splitlines()
    lines = lines[:2] + [ln for ln in lines[2:] if ln.strip()]
    lines[0] = f"{info['n_rows']:12d}"
    path.write_text("\n".join(lines) + "\n")
    return info["n_rows"]


def write_dr(path, r, y, title: str, kind: str = "D(r)") -> pathlib.Path:
    """Write in the format RMCProfile reads. The title records where the data
    came from, rather than an unrelated experimental file's description."""
    path = pathlib.Path(path)
    r, y = np.asarray(r), np.asarray(y)
    title = title.replace("\n", " ")
    out = [f"{len(r):12d}", f"rmc {kind}# {title}"]
    out += [f"{ri:.6g}\t{yi:.5f}" for ri, yi in zip(r, y)]
    path.write_text("\n".join(out) + "\n")
    return path


def provenance(source: str, filters: dict | None = None) -> str:
    stamp = datetime.date.today().isoformat()
    f = ", ".join(f"{k}={v}" for k, v in (filters or {}).items()) or "none"
    return f"SYNTHETIC from {source}; filters: {f}; made {stamp}"


def read_pdf_csv(path):
    """RMCProfile *_PDF1.csv -> DataFrame with columns r, calc, expt."""
    df = pd.read_csv(path, header=0, sep=r"\s*,\s*", engine="python")
    df = df.iloc[:, :3]
    df.columns = ["r", "calc", "expt"]
    return df.astype(float)


def read_partials_csv(path):
    """RMCProfile *_PDFpartials.csv -> DataFrame (r + one column per pair)."""
    df = pd.read_csv(path, header=0, sep=r"\s*,\s*", engine="python")
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    df.columns = ["r"] + [c.strip() for c in df.columns[1:]]
    return df.astype(float)


def dr_from_calc(csv_path, out_path, r_max: float | None = None,
                 filters: dict | None = None):
    """Make a synthetic-target .dr from the calculated column of a PDF csv
    (the step currently done by copy-paste). Trims to r_max (use the half box)."""
    df = read_pdf_csv(csv_path)
    if r_max is not None:
        df = df[df["r"] <= r_max + 1e-9]
    title = provenance(pathlib.Path(csv_path).name, filters)
    return write_dr(out_path, df["r"].to_numpy(), df["calc"].to_numpy(), title)
