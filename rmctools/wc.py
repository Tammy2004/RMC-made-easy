"""Warren-Cowley short-range order: calculate, write/read fit targets, and
Monte Carlo atom swapping to reach a target.

Replaces WC_calc.py, WCP_input_formater.py and WC_MC_v1.py with functions
that take arguments instead of input() prompts.

Definitions
-----------
p[s, A, B]  probability that a shell-s neighbour of an A atom is a B atom
alpha[s, A, B] = (p - c_B) / (delta_AB - c_B)     (multicomponent definition)
For cross terms (A != B) this equals the binary form 1 - p / c_B, which is
what the MC step uses, so only cross terms are fitted (diagonals are 'X').
Arrays are indexed by shell 1..N at positions 0..N-1.
"""
from __future__ import annotations

import pathlib
import time
from dataclasses import dataclass

import numpy as np

from . import lattice
from .rmc6f import Config, write_rmc6f


# ------------------------------------------------------------------ results
@dataclass
class WCResult:
    labels: list[str]
    structure: str
    shell_sizes: list[int]          # neighbours per shell (12, 6, 24, … for fcc)
    counts: np.ndarray              # (S, T, T) pair counts
    prob: np.ndarray                # (S, T, T)
    alpha: np.ndarray               # (S, T, T)
    hist: np.ndarray                # (S, T, T, zmax+1) atoms of type A with k B-neighbours

    def pair_names(self, cross_only=False):
        T = len(self.labels)
        return [(i, j, self.labels[i] + self.labels[j]) for i in range(T) for j in range(T)
                if not (cross_only and i == j)]


def calculate(cfg: Config, n_shells: int, structure: str | None = None) -> WCResult:
    structure = structure or lattice.detect_structure(cfg)
    if structure is None:
        raise ValueError("could not tell whether this is FCC or BCC; pass structure=")
    vecs = lattice.shells(structure, cfg.supercell, n_shells)
    conn, shell_of = lattice.neighbour_table(cfg, vecs)
    return _from_conn(cfg.types, conn, shell_of, cfg.labels, cfg.concentrations,
                      structure, [len(v) for v in vecs])


def _from_conn(types, conn, shell_of, labels, conc, structure, sizes) -> WCResult:
    T, S = len(labels), len(sizes)
    tb = types[conn]                                   # (N, Z) neighbour types
    zmax = max(sizes)
    counts = np.zeros((S, T, T), np.int64)
    hist = np.zeros((S, T, T, zmax + 1), np.int64)
    for s in range(S):
        cols = tb[:, shell_of == s]                    # (N, z_s)
        per_atom = np.stack([(cols == b).sum(1) for b in range(T)], 1)   # (N, T)
        for a in range(T):
            sel = per_atom[types == a]
            counts[s, a] = sel.sum(0)
            for b in range(T):
                hist[s, a, b] += np.bincount(sel[:, b], minlength=zmax + 1)[:zmax + 1]
    prob = counts / counts.sum(axis=2, keepdims=True)
    delta = np.eye(T)[None]
    alpha = (prob - conc[None, None, :]) / (delta - conc[None, None, :])
    return WCResult(list(labels), structure, list(sizes), counts, prob, alpha, hist)


# ------------------------------------------------------------- .dat output
def write_wc_dat(res: WCResult, cfg: Config, path=None) -> pathlib.Path:
    """Same layout as WC_calc.py's <name>_WC.dat (shell 0 = the atom itself)."""
    path = pathlib.Path(path or cfg.path.with_name(cfg.stem + "_WC.dat"))
    L = res.labels
    head = "Shell\t" + "\t".join(a + b for a in L for b in L) + "\t"
    out = ["Warren Cowley parameters", "",
           "N.B. These are notated in the form AB meaning finding an atom of B around and atom of A",
           "N.B. The definition of the WC parameter uses the multicomponent definition (i.e. the expression containing a delta) ",
           "", f"Original Filename: {cfg.path.name if cfg.path else ''}",
           f"Structure = {res.structure}",
           f"No of atom types = {len(L)}", f"Atom Types = {L}",
           f"No. of atoms = {list(cfg.counts)}", f"No. of unit cells = {list(cfg.supercell)}",
           f"Cell dimensions = {list(cfg.cell)}", "", "WC parameters", head]
    T = len(L)
    self_alpha = np.ones((T, T))         # shell 0: atom itself
    self_prob = np.eye(T)
    rows_a = [self_alpha] + list(res.alpha)
    rows_p = [self_prob] + list(res.prob)
    for s, m in enumerate(rows_a):
        out.append(f"{s}\t" + "\t".join(repr(float(x)) for x in m.ravel()) + "\t")
    out += ["", "Probabilities", head]
    for s, m in enumerate(rows_p):
        out.append(f"{s}\t" + "\t".join(repr(float(x)) for x in m.ravel()) + "\t")
    out += ["", "", "************************************", "Histograms",
            "The following lines contain the WC histograms for the shells"]
    for s in range(len(res.shell_sizes)):
        out += ["", f"Shell {s + 1}", "Num_neigh\t" + "\t".join(a + b for a in L for b in L) + "\t"]
        for k in range(res.shell_sizes[s] + 1):
            out.append(f"{k}\t" + "\t".join(str(int(res.hist[s, a, b, k]))
                                            for a in range(T) for b in range(T)) + "\t")
    path.write_text("\n".join(out) + "\n")
    return path


def read_wc_dat(path):
    """Parse a *_WC.dat (from either the old script or this module).
    Returns (labels, alpha) with alpha shaped (S, T, T) for shells 1..S."""
    labels, table, pairs, inside = None, {}, None, False
    for line in pathlib.Path(path).read_text().splitlines():
        s = line.strip()
        if s.startswith("Atom Types ="):
            labels = [x.strip(" '\"") for x in s.split("=", 1)[1].strip(" []").split(",")]
        elif s == "WC parameters":
            inside = True
        elif inside and (s.startswith("Probabilities") or s.startswith("Histograms")):
            break
        elif inside and s.startswith("Shell"):
            pairs = s.split()[1:]
        elif inside and pairs and s and s.split()[0].isdigit():
            parts = s.split()
            table[int(parts[0])] = [float(x) for x in parts[1:1 + len(pairs)]]
    if labels is None:
        raise ValueError(f"{path}: no 'Atom Types =' line, cannot tell which species")
    T = len(labels)
    shells_ = sorted(k for k in table if k > 0)
    alpha = np.array([np.reshape(table[k], (T, T)) for k in shells_])
    return labels, alpha


# ------------------------------------------------------------- fit targets
def write_fit(path, labels, alpha, fit_mask=None) -> pathlib.Path:
    """WC_MC fit file: one block per shell (0..S); 'X' = not fitted.
    By default only cross terms are fitted (see module docstring)."""
    T = len(labels)
    S = len(alpha)
    if fit_mask is None:
        fit_mask = ~np.eye(T, dtype=bool)[None].repeat(S, 0)
    out = ["Shell 0"] + [" ".join(["X"] * T)] * T
    for s in range(S):
        out.append(f"Shell {s + 1}")
        for i in range(T):
            out.append("  ".join(repr(float(alpha[s, i, j])) if fit_mask[s, i, j] else "X"
                                 for j in range(T)))
    path = pathlib.Path(path)
    path.write_text("\n".join(out) + "\n")
    return path


def wc_dat_to_fit(dat_path, fit_path=None) -> pathlib.Path:
    """The WCP_input_formater.py step. Refuses to guess species."""
    labels, alpha = read_wc_dat(dat_path)
    dat_path = pathlib.Path(dat_path)
    fit_path = fit_path or dat_path.with_name(dat_path.stem + "_fit.txt")
    return write_fit(fit_path, labels, alpha)


def read_fit(path, n_types: int):
    """Returns (target, mask) both (S, T, T) for shells 1..S."""
    blocks, cur = {}, None
    for line in pathlib.Path(path).read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "Shell":
            cur = int(p[1])
            blocks[cur] = []
        else:
            blocks[cur].append(p)
    shells_ = sorted(k for k in blocks if k > 0)
    S, T = len(shells_), n_types
    target = np.zeros((S, T, T))
    mask = np.zeros((S, T, T), bool)
    for si, k in enumerate(shells_):
        rows = blocks[k]
        if len(rows) != T or any(len(r) != T for r in rows):
            raise ValueError(f"{path}: shell {k} is not a {T}x{T} block")
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                if v != "X":
                    target[si, i, j] = float(v)
                    mask[si, i, j] = True
    return target, mask


# ------------------------------------------------------------- Monte Carlo
@dataclass
class MCResult:
    cfg: Config
    alpha_start: np.ndarray
    alpha_final: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    history: list            # (moves, accepted, cost, alpha copy)
    moves: int
    accepted: int
    check_max_error: float   # running alpha vs recomputed from scratch


def monte_carlo(cfg: Config, fit_path, n_moves: int, structure: str | None = None,
                weight: float = 1e8, report_every: int = 10000, seed: int | None = None,
                progress=None) -> MCResult:
    """Swap unlike atoms to drive WC parameters toward the fit file.

    The number of shells is taken from the fit file, so it can't mismatch.
    weight scales the cost (sum of squared WC errors) in the Metropolis test,
    as the 1e8 factor did in WC_MC_v1.py.
    progress(moves, accepted, cost) is called every report_every moves (for a GUI).
    """
    rng = np.random.default_rng(seed)
    T = len(cfg.labels)
    target, mask = read_fit(fit_path, T)
    S = len(target)
    structure = structure or lattice.detect_structure(cfg)
    vecs = lattice.shells(structure, cfg.supercell, S)
    sizes = np.array([len(v) for v in vecs])
    conn, shell_of = lattice.neighbour_table(cfg, vecs)
    conc = cfg.concentrations
    counts_by_type = np.asarray(cfg.counts, float)

    types = cfg.types.copy()
    res0 = _from_conn(types, conn, shell_of, cfg.labels, conc, structure, list(sizes))
    bonds = res0.counts.astype(float)            # (S, T, T)
    # alpha = 1 - bonds / (z_s * N_A * c_B)  (binary form; equals multicomponent for A != B)
    norm = sizes[:, None, None] * counts_by_type[None, :, None] * conc[None, None, :]

    def alpha_of(b):
        return 1 - b / norm

    alpha = alpha_of(bonds)
    cost = float((((alpha - target) ** 2) * mask).sum())
    members = [list(np.flatnonzero(types == t)) for t in range(T)]
    pos_in = np.empty(len(types), np.int64)
    for t in range(T):
        for k, i in enumerate(members[t]):
            pos_in[i] = k

    history = [(0, 0, cost, alpha.copy())]
    accepted = 0
    for move in range(1, n_moves + 1):
        t1, t2 = rng.choice(T, 2, replace=False)
        ka = rng.integers(len(members[t1]))
        kb = rng.integers(len(members[t2]))
        a, b = members[t1][ka], members[t2][kb]
        d = np.zeros((S, T, T))
        for x, tx, ty in ((a, t1, t2), (b, t2, t1)):
            nb = conn[x]
            keep = (nb != a) & (nb != b)
            tn = types[nb[keep]]
            sh = shell_of[keep]
            np.add.at(d, (sh, tx, tn), -1)
            np.add.at(d, (sh, tn, tx), -1)
            np.add.at(d, (sh, ty, tn), +1)
            np.add.at(d, (sh, tn, ty), +1)
        new_alpha = alpha_of(bonds + d)
        new_cost = float((((new_alpha - target) ** 2) * mask).sum())
        dc = (new_cost - cost) * weight
        if dc <= 0 or rng.random() < np.exp(-dc):
            types[a], types[b] = t2, t1
            members[t1][ka], members[t2][kb] = b, a
            bonds += d
            alpha, cost = new_alpha, new_cost
            accepted += 1
        if move % report_every == 0 or move == n_moves:
            history.append((move, accepted, cost, alpha.copy()))
            if progress:
                progress(move, accepted, cost)

    check = _from_conn(types, conn, shell_of, cfg.labels, conc, structure, list(sizes))
    out = Config(labels=cfg.labels, counts=cfg.counts, supercell=cfg.supercell, cell=cfg.cell,
                 types=types, frac=cfg.frac.copy(), ref=cfg.ref.copy(), header={}, path=None)
    err = float(np.abs((check.alpha - alpha)[mask]).max()) if mask.any() else 0.0
    return MCResult(out, res0.alpha, check.alpha, target, mask, history,
                    n_moves, accepted, err)


def save_mc(res: MCResult, source: Config, suffix: str, owner: str = "", folder=None) -> dict:
    """Writes <stem>_postMC_<suffix>.rmc6f and a log table; returns paths."""
    stem = source.stem
    folder = pathlib.Path(folder) if folder else (source.path.parent if source.path else pathlib.Path("."))
    cfg_path = write_rmc6f(res.cfg, folder / f"{stem}_postMC_{suffix}.rmc6f", owner=owner,
                           generated_by="rmctools.wc.monte_carlo")
    T = len(source.labels)
    S = len(res.target)
    cols = [f"s{s + 1}_{source.labels[i]}{source.labels[j]}"
            for s in range(S) for i in range(T) for j in range(T) if res.mask[s, i, j]]
    lines = ["moves\taccepted\tcost\t" + "\t".join(cols)]
    for mv, acc, cost, al in res.history:
        lines.append(f"{mv}\t{acc}\t{cost:.6e}\t" + "\t".join(f"{v:.6f}" for v in al[res.mask]))
    log = folder / f"{stem}_count_{suffix}.txt"
    log.write_text("\n".join(lines) + "\n")
    return {"rmc6f": cfg_path, "log": log}


# ------------------------------------------------------------------ plots
def plot_wc(res: WCResult, target: np.ndarray | None = None, ax=None):
    """WC parameter vs shell for each cross pair (the broken plot option,
    reimplemented). target (S,T,T) is overlaid as open markers if given."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(7, 4.5))[1]
    S = len(res.alpha)
    x = np.arange(1, S + 1)
    for i, j, name in res.pair_names(cross_only=True):
        if j < i:
            continue                       # AB and BA hold the same information
        line, = ax.plot(x, res.alpha[:, i, j], "o-", label=name)
        if target is not None:
            ax.plot(x, target[:S, i, j], "s--", mfc="none", color=line.get_color(),
                    label=f"{name} target")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("Shell")
    ax.set_ylabel("Warren–Cowley α")
    ax.set_xticks(x)
    ax.legend(fontsize=8)
    return ax.figure
