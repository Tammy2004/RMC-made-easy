"""Read RMCProfile run outputs and gather a whole sweep into one table.

Runs are matched to their parameters through the sweep manifest
(Full_config.txt / manifest.tsv, keyed by task id), not by parsing
folder names, so any number of swept parameters works.
"""
from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd

from .drfile import read_pdf_csv


def read_chi2(path) -> pd.DataFrame:
    """*.chi2 -> columns moves_acc, moves_gen, moves_tested, chi2, chi2_expt1 (, expt2…)."""
    df = pd.read_csv(path, sep=r"\s+", engine="python")
    df.columns = [c.strip() for c in df.columns]
    ren = {"m_accepted": "moves_acc", "m_generated": "moves_gen",
           "m_tested": "moves_tested"}
    ren.update({c: f"chi2_expt{c.split('_')[1]}" for c in df.columns if c.startswith("Expt_")})
    return df.rename(columns=ren)


def parse_stdout_log(path) -> pd.DataFrame:
    """RMCProfile screen output (the *_rmcprofile_log.txt the sbatch writes),
    block by block: moves, chi2/dof and the Swap row of the refinement summary."""
    text = pathlib.Path(path).read_text(errors="replace")
    rows = []
    for block in re.split(r"-{10,}>", text):
        m_acc = re.search(r"Moves accepted\s*::\s*(\d+)", block)
        if m_acc is None:
            continue
        m_gen = re.search(r"Moves generated\s*::\s*(\d+)", block)
        chi2 = re.search(r"Chi\^2/dof\s*=\s*([\d.eE+\-]+)", block)
        swap = re.search(r"^\s*Swap\s+(\d+)\s+([*\d.]+)\s+([\d.]+)\s+([\d.]+)",
                         block, re.MULTILINE)
        dx2 = swap.group(2) if swap else None
        rows.append({
            "moves_acc": int(m_acc.group(1)),
            "moves_gen": int(m_gen.group(1)) if m_gen else np.nan,
            "chi2_dof": float(chi2.group(1)) if chi2 else np.nan,
            "swap_n_acc": int(swap.group(1)) if swap else np.nan,
            "swap_dx2": float(dx2) if dx2 and "*" not in dx2 else np.nan,
        })
    return pd.DataFrame(rows)


def read_manifest(path) -> pd.DataFrame:
    """Full_config.txt (tab separated, first column 'id')."""
    df = pd.read_csv(path, sep=r"\t|\s{2,}|,", engine="python")
    df.columns = [c.strip() for c in df.columns]
    return df


def collect_sweep(results_dir, manifest_path) -> pd.DataFrame:
    """One row per run: every manifest parameter + paths + final chi2 + status.

    A task folder is found by its 'task_<id>_' prefix. Missing or unreadable
    output is reported in a 'status' column instead of being silently dropped.
    """
    results_dir = pathlib.Path(results_dir)
    man = read_manifest(manifest_path)
    folders = {}
    for d in results_dir.rglob("task_*"):
        m = re.match(r"task_(\d+)", d.name)
        if d.is_dir() and m:
            folders[int(m.group(1))] = d

    rows = []
    for _, p in man.iterrows():
        tid = int(p["id"])
        row = p.to_dict()
        d = folders.get(tid)
        row.update(folder=d, chi2_path=None, pdf_path=None, log_path=None,
                   chi2_final=np.nan, moves_gen_final=np.nan, status="ok")
        if d is None:
            row["status"] = "no folder"
            rows.append(row)
            continue
        chi2 = next(iter(d.glob("*.chi2")), None)
        row["chi2_path"] = chi2
        row["pdf_path"] = next(iter(d.glob("*PDF1.csv")), None)
        row["log_path"] = next(iter(d.glob("*_rmcprofile_log.txt")), None)
        if chi2 is None:
            row["status"] = "no .chi2"
        else:
            try:
                c = read_chi2(chi2)
                row["chi2_final"] = c["chi2_expt1"].iloc[-1]
                row["moves_gen_final"] = c["moves_gen"].iloc[-1]
            except Exception as exc:  # report, don't hide
                row["status"] = f"bad .chi2: {exc}"
        rows.append(row)
    return pd.DataFrame(rows)


def flag_outliers(summary: pd.DataFrame, params: list[str], factor: float = 5.0) -> pd.DataFrame:
    """Mark runs whose final chi2 is > factor x the median of runs that differ
    from it in only one parameter (its neighbours). Catches failed/stalled runs."""
    s = summary.copy()
    s["outlier"] = False
    for i, row in s.iterrows():
        neigh = []
        for p in params:
            mask = np.ones(len(s), bool)
            for q in params:
                if q != p:
                    mask &= (s[q] == row[q]).to_numpy()
            mask &= (s.index != i)
            neigh.extend(s.loc[mask, "chi2_final"].dropna().tolist())
        if neigh and row["chi2_final"] > factor * np.median(neigh):
            s.at[i, "outlier"] = True
    return s


def load_pdf(path):
    return read_pdf_csv(path)
