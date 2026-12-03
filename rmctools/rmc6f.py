"""Read and write RMCProfile .rmc6f configuration files.

One reader shared by every tool (WC, MC, Clapp, checker), replacing the four
copies that lived in the original scripts.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    labels: list[str]                 # atom types, in file order, e.g. ["Ni", "Cr"]
    counts: list[int]                 # number of each type
    supercell: tuple[int, int, int]   # unit cells along a, b, c
    cell: tuple[float, ...]           # a, b, c (Å), alpha, beta, gamma (deg)
    types: np.ndarray                 # (N,) int index into labels
    frac: np.ndarray                  # (N, 3) fractional coords of the whole box
    ref: np.ndarray                   # (N, 4) the trailing integer columns (site, cell x/y/z)
    header: dict = field(default_factory=dict)  # every "Key: value" header line, raw
    path: pathlib.Path | None = None

    # ------------------------------------------------------------ properties
    @property
    def n_atoms(self) -> int:
        return len(self.types)

    @property
    def concentrations(self) -> np.ndarray:
        c = np.asarray(self.counts, float)
        return c / c.sum()

    @property
    def lattice_parameter(self) -> tuple[float, float, float]:
        return tuple(self.cell[i] / self.supercell[i] for i in range(3))

    @property
    def number_density(self) -> float:
        a, b, c = self.cell[:3]
        return self.n_atoms / (a * b * c)  # orthogonal cells only

    @property
    def half_box(self) -> float:
        """Largest r (Å) a PDF can be calculated to without self-images."""
        return min(self.cell[:3]) / 2

    @property
    def stem(self) -> str:
        """File name without the final extension (keeps any other dots)."""
        return self.path.stem if self.path else "config"

    # ------------------------------------------------------- lattice helpers
    def grid(self) -> np.ndarray:
        """Integer coordinates on a grid of half unit cells, wrapped into
        0 .. 2U-1. FCC and BCC sites all fall on this grid."""
        n = 2 * np.asarray(self.supercell)
        g = np.rint(self.frac * n).astype(np.int64)
        return np.mod(g, n)

    def grid_offsets(self) -> np.ndarray:
        """How far each atom sits from its grid point, in half-cell units."""
        n = 2 * np.asarray(self.supercell)
        x = self.frac * n
        d = x - np.rint(x)
        return np.abs(d).max(axis=1)


# ---------------------------------------------------------------- reading
def read_rmc6f(path) -> Config:
    path = pathlib.Path(path)
    lines = path.read_text(errors="replace").splitlines()

    header: dict[str, str] = {}
    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith("Atoms:"):
            start = i + 1
            break
        if ":" in line:
            key, _, val = line.partition(":")
            header[key.strip()] = val.strip()
    if start is None:
        raise ValueError(f"{path.name}: no 'Atoms:' line found")

    def get(*keys: str):
        """First header value whose key starts with any of keys (case-insensitive)."""
        for k, v in header.items():
            kl = k.lower()
            if any(kl.startswith(q.lower()) for q in keys):
                return v
        return None

    atom_lines = [ln.split() for ln in lines[start:] if ln.strip()]
    # Atom types and counts: from the header if present, otherwise from the atom list
    # (some RMCProfile tools, e.g. gaussdist, write a shorter header).
    labels_s = get("Atom types present", "Atom types")
    counts_s = get("Number of each atom type", "Number of each")
    if labels_s:
        labels = labels_s.split()
    else:
        labels = []
        for p_ in atom_lines:
            if p_[1] not in labels:
                labels.append(p_[1])
    counts = [int(x) for x in counts_s.split()] if counts_s else \
        [sum(1 for p_ in atom_lines if p_[1] == lab) for lab in labels]

    sc = get("Supercell dimensions", "Supercell")
    if sc is None:
        raise ValueError(f"{path.name}: no 'Supercell dimensions' line; WC/Clapp need the "
                         "number of unit cells. Header keys found: " + ", ".join(header))
    supercell = tuple(int(float(x)) for x in sc.split()[:3])
    cell_s = get("Cell (Ang/deg)", "Cell")
    if cell_s:
        cell = tuple(float(x) for x in cell_s.split()[:6])
    else:
        # fall back to the lattice vectors (three lines after 'Lattice vectors')
        i = next((k for k, ln in enumerate(lines) if ln.lower().startswith("lattice vectors")), None)
        if i is None:
            raise ValueError(f"{path.name}: no 'Cell' or 'Lattice vectors' lines")
        vec = [[float(x) for x in lines[i + j].split()] for j in (1, 2, 3)]
        cell = (vec[0][0], vec[1][1], vec[2][2], 90.0, 90.0, 90.0)
    if len(labels) != len(counts):
        raise ValueError(f"{path.name}: {len(labels)} atom types but {len(counts)} counts")

    lab_index = {lab: i for i, lab in enumerate(labels)}
    types, frac, ref = [], [], []
    for ln, line in enumerate(lines[start:], start=start + 1):
        parts = line.split()
        if not parts:
            continue
        try:
            el = parts[1]
            types.append(lab_index[el])
        except KeyError:
            raise ValueError(f"{path.name} line {ln}: atom type '{parts[1]}' "
                             f"is not in the header list {labels}") from None
        # columns: idx  El  [1]  x y z  site cx cy cz
        frac.append([float(parts[3]), float(parts[4]), float(parts[5])])
        ref.append([int(p) for p in parts[6:10]] if len(parts) >= 10 else [0, 0, 0, 0])

    cfg = Config(labels=labels, counts=counts, supercell=supercell, cell=cell,
                 types=np.asarray(types, np.int64), frac=np.asarray(frac, float),
                 ref=np.asarray(ref, np.int64), header=header, path=path)
    found = np.bincount(cfg.types, minlength=len(labels)).tolist()
    if found != counts:
        raise ValueError(f"{path.name}: header says {dict(zip(labels, counts))} "
                         f"but the atom list has {dict(zip(labels, found))}")
    return cfg


# ---------------------------------------------------------------- writing
def write_rmc6f(cfg: Config, path, owner: str = "", comment: str = "None",
                generated_by: str = "rmctools") -> pathlib.Path:
    """Write cfg, atoms grouped by type (RMCProfile expects this)."""
    path = pathlib.Path(path)
    a, b, c = cfg.cell[:3]
    order = np.argsort(cfg.types, kind="stable")
    out = [
        "(Version 6f format configuration file)",
        f"(Generated by {generated_by})",
        f"Metadata owner:     {owner}",
        f"Metadata comment:   {comment}",
        f"Number of types of atoms:           {len(cfg.labels)}",
        "Atom types present:                 " + "  ".join(cfg.labels),
        "Number of each atom type:           " + "  ".join(str(n) for n in cfg.counts),
        "Number of moves generated:           0",
        "Number of moves tried:               0",
        "Number of moves accepted:            0",
        "Number of prior configuration saves: 0",
        f"Number of atoms:                     {cfg.n_atoms}",
        f"Number density (Ang^-3):                 {cfg.number_density:.6f}",
        "Supercell dimensions:                " + "  ".join(str(u) for u in cfg.supercell),
        "Cell (Ang/deg):    " + "   ".join(f"{v:.6f}" for v in cfg.cell),
        "Lattice vectors (Ang):",
        f"   {a:.6f}    0.000000    0.000000",
        f"    0.000000   {b:.6f}    0.000000",
        f"    0.000000    0.000000   {c:.6f}",
        "Atoms:",
    ]
    for n, i in enumerate(order, start=1):
        x, y, z = cfg.frac[i]
        r = cfg.ref[i]
        out.append(f"{n:6d}   {cfg.labels[cfg.types[i]]} [1]  {x:.15f}  {y:.15f}  {z:.15f}"
                   f"     {r[0]}  {r[1]:3d}  {r[2]:3d}  {r[3]:3d}")
    path.write_text("\n".join(out) + "\n")
    return path
