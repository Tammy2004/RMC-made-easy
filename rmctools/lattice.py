"""Neighbour shells for FCC and BCC lattices.

Vectors are in half-unit-cell grid units (the grid Config.grid() uses), so an
FCC nearest neighbour is (0, 1, 1). This replaces Warren_Cowley_positions.txt
and the hard-coded FCC distance list in WC_MC_v1.py.
"""
from __future__ import annotations

import numpy as np

STRUCTURES = ("fcc", "bcc")


def _on_lattice(v: np.ndarray, structure: str) -> np.ndarray:
    if structure == "fcc":
        return (v.sum(axis=1) % 2) == 0
    if structure == "bcc":
        par = v % 2
        return (par == par[:, :1]).all(axis=1)
    raise ValueError(f"structure must be one of {STRUCTURES}, not {structure!r}")


def max_shell(structure: str, supercell) -> int:
    """Largest shell whose vectors are all shorter than half the box, so every
    neighbour is a distinct atom (no double counting through the boundary).
    Works for non-cubic supercells too."""
    return len(shells(structure, supercell, n_shells=None))


def shells(structure: str, supercell, n_shells: int | None) -> list[np.ndarray]:
    """List of (k, 3) int arrays: shell 1, 2, … (shell 0 = the atom itself is
    not included). n_shells=None returns every complete shell that fits."""
    half = int(min(supercell))           # half box in grid units = U
    R = half
    ax = np.arange(-R, R + 1)
    v = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    v = v[_on_lattice(v, structure)]
    d2 = (v ** 2).sum(axis=1)
    v, d2 = v[d2 > 0], d2[d2 > 0]
    out = []
    for r2 in np.unique(d2):
        if r2 >= half ** 2:              # shell reaches half the box: stop
            break
        out.append(v[d2 == r2])
        if n_shells is not None and len(out) == n_shells:
            break
    if n_shells is not None and len(out) < n_shells:
        raise ValueError(f"only {len(out)} complete {structure} shells fit in a "
                         f"{tuple(supercell)} supercell; asked for {n_shells}")
    return out


def shell_distances(structure: str, supercell, n_shells: int, a: float = 1.0) -> list[float]:
    """Shell radii in units of the lattice parameter (or Å if a is given)."""
    return [float(np.sqrt((s[0] ** 2).sum()) / 2 * a) for s in shells(structure, supercell, n_shells)]


def detect_structure(cfg, tol: float = 0.25) -> str | None:
    """Guess fcc/bcc from site occupancy of the half-cell grid."""
    g = cfg.grid()
    for s in STRUCTURES:
        if _on_lattice(g, s).mean() > 1 - tol and cfg.n_atoms == {"fcc": 4, "bcc": 2}[s] * int(np.prod(cfg.supercell)):
            return s
    return None


def site_lookup(cfg) -> np.ndarray:
    """3D array over the grid: atom index at each site, -1 if empty.
    Raises if two atoms round onto the same site."""
    n = 2 * np.asarray(cfg.supercell)
    g = cfg.grid()
    lut = -np.ones(tuple(n), np.int64)
    lin = np.ravel_multi_index(g.T, tuple(n))
    if len(np.unique(lin)) != len(lin):
        raise ValueError("two or more atoms round onto the same lattice site; atoms may "
                         "have moved too far off-site, or the structure is wrong")
    lut.reshape(-1)[lin] = np.arange(cfg.n_atoms)
    return lut


def neighbour_table(cfg, shell_vecs: list[np.ndarray]):
    """conn[i, j] = index of atom i's j-th neighbour; shell_of[j] = its shell (0-based).
    This is the 'connection matrix' used by the Monte Carlo step."""
    n = 2 * np.asarray(cfg.supercell)
    lut = site_lookup(cfg)
    vecs = np.concatenate(shell_vecs)
    shell_of = np.concatenate([np.full(len(s), k) for k, s in enumerate(shell_vecs)])
    g = cfg.grid()
    nb = np.mod(g[:, None, :] + vecs[None, :, :], n)
    conn = lut[nb[..., 0], nb[..., 1], nb[..., 2]]
    if (conn < 0).any():
        bad = int((conn < 0).any(axis=1).sum())
        raise ValueError(f"{bad} atoms have an empty neighbour site. You may have "
                         "chosen the wrong structure, or atoms have moved too far off-site.")
    return conn, shell_of
