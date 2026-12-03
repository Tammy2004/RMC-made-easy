"""Real-space data files (.dr / .gr) and RMCProfile PDF output (.csv)."""
from __future__ import annotations

import datetime
import pathlib

import numpy as np
import pandas as pd


def read_dr(path):
    """Returns (r, y, n_declared, title). Line 1 = point count, line 2 = title."""
    path = pathlib.Path(path)
    lines = path.read_text(errors="replace").splitlines()
    n_declared = int(lines[0].split()[0])
    title = lines[1].strip() if len(lines) > 1 else ""
    data = np.loadtxt(lines[2:], ndmin=2)
    return data[:, 0], data[:, 1], n_declared, title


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
