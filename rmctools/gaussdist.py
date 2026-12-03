"""Run RMCProfile's interactive `gaussdist` tool without typing.

Answers are piped in, in the order gaussdist asks (taken from a recorded
v6.7.9 session):

  configuration file name
  worry about inequivalent sites?          Y/N   (only N supported here)
  variance U (Å²)
  correlated moving of atoms?              Y/N
  for each pair (1,1), (1,2), …, (T,T):   bonding distance cutoff (Å), 0 = non-bonding
                                                 (asked only if correlated = Y)
  gaussian narrowing parameter                   (asked only if correlated = Y)
  bin distribution for visualisation?     Y/N

gaussdist always writes 'out.rmc6f' in the working folder, so each call runs
in its own temporary folder and the result is copied to the name you give.
gaussdist picks its own random seeds; they are read from its output and
returned so a run can be documented (they cannot be set).
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np

from .env import find_program
from .rmc6f import read_rmc6f


@dataclass
class GaussdistResult:
    output: pathlib.Path
    seeds: tuple[int, ...]
    log: str
    answers: str
    max_offset_halfcells: float      # worst distance from a lattice site after displacing


def suggest_cutoff(cfg, structure: str = "fcc") -> float:
    """Bonding cutoff halfway between the first and second neighbour shells."""
    a = cfg.lattice_parameter[0]
    d1, d2 = (a / np.sqrt(2), a) if structure == "fcc" else (a * np.sqrt(3) / 2, a)
    return round((d1 + d2) / 2, 3)


def build_answers(cfg_name: str, n_types: int, u: float, correlated: bool,
                  cutoffs, narrowing: float) -> str:
    lines = [cfg_name, "N", f"{u:g}", "Y" if correlated else "N"]
    if correlated:
        pairs = [(i, j) for i in range(n_types) for j in range(i, n_types)]
        if np.isscalar(cutoffs):
            cutoffs = [cutoffs] * len(pairs)
        if len(cutoffs) != len(pairs):
            raise ValueError(f"need {len(pairs)} cutoffs (pairs {pairs}), got {len(cutoffs)}")
        lines += [f"{c:g}" for c in cutoffs]
        lines.append(f"{narrowing:g}")
    lines.append("N")
    return "\n".join(lines) + "\n"


def run(cfg_path, out_path, u: float, correlated: bool = True, cutoffs=None,
        narrowing: float = 0.45, exe: str = "gaussdist", timeout: int = 3600,
        env: dict | None = None) -> GaussdistResult:
    cfg_path = pathlib.Path(cfg_path)
    out_path = pathlib.Path(out_path)
    cfg = read_rmc6f(cfg_path)
    if u <= 0:
        raise ValueError("U must be > 0")
    if correlated and cutoffs is None:
        cutoffs = suggest_cutoff(cfg)
    answers = build_answers(cfg_path.name, len(cfg.labels), u, correlated, cutoffs, narrowing)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        shutil.copy(cfg_path, tmp / cfg_path.name)
        exe_path = find_program(exe, env)
        proc = subprocess.run([exe_path], input=answers, text=True, cwd=tmp,
                              capture_output=True, timeout=timeout, env=env)
        log = proc.stdout + proc.stderr
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.with_suffix(".gaussdist.log").write_text(answers + "\n----\n" + log)
        produced = tmp / "out.rmc6f"
        if not produced.exists():
            raise RuntimeError("gaussdist did not write out.rmc6f. Its output was:\n" + log[-3000:])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(produced, out_path)
    if correlated and re.search(r"Coordination number\s+Number of atoms\s+\(%\)\s*\n\s*Enter", log):
        raise RuntimeError("gaussdist found no bonded pairs (empty coordination summary): "
                           "the bonding cutoffs are shorter than the nearest-neighbour distance, "
                           "so correlated motion had no effect. Output kept at " + str(out_path))
    seeds = tuple(int(s) for s in re.findall(r"Random seed #\d+ is\s+(\d+)", log))
    moved = read_rmc6f(out_path)
    return GaussdistResult(out_path, seeds, log, answers, float(moved.grid_offsets().max()))
