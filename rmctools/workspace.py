"""Working copies: copy a run's files into a new, clearly named folder so the
originals are never edited.

Folder name:  <System>_<label>_<YYYYMMDD>_<NN>
  System  composition from the configuration, e.g. Ni66Cr33 (whole percent, rounded down)
  label   your short description, e.g. qdamp-study (spaces become '-')
  NN      01, 02, … so a new copy never overwrites an existing one
e.g.  Ni66Cr33_qdamp-study_20261203_01

The files keep their names (RMCProfile pairs <stem>.dat with <stem>.rmc6f).
working_copy.json in the folder records where each file came from, its size
and a SHA-256 checksum, so you can always trace or verify the originals.
"""
from __future__ import annotations

import datetime
import getpass
import hashlib
import json
import pathlib
import re
import shutil

from .datfile import DatFile
from .rmc6f import read_rmc6f

INFO_FILE = "working_copy.json"


def system_name(cfg) -> str:
    total = sum(cfg.counts)
    return "".join(f"{lab}{int(100 * n / total)}" for lab, n in zip(cfg.labels, cfg.counts))


def clean_label(label: str) -> str:
    s = re.sub(r"\s+", "-", (label or "").strip())
    s = re.sub(r"[^A-Za-z0-9.\-]+", "", s)        # no _ so the name splits cleanly
    return re.sub(r"-{2,}", "-", s).strip("-.")


def folder_name(system: str, label: str, date: datetime.date | None = None, n: int = 1) -> str:
    date = date or datetime.date.today()
    parts = [system] + ([clean_label(label)] if clean_label(label) else []) + \
        [date.strftime("%Y%m%d"), f"{n:02d}"]
    return "_".join(parts)


def next_folder(parent, system: str, label: str, date=None) -> pathlib.Path:
    parent = pathlib.Path(parent)
    base = folder_name(system, label, date, 1)[:-3]          # without _NN
    used = [int(m.group(1)) for p in parent.glob(base + "_*")
            if (m := re.fullmatch(re.escape(base) + r"_(\d{2,})", p.name))]
    return parent / folder_name(system, label, date, max(used, default=0) + 1)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def files_for_run(dat_path, cfg_path=None) -> list[pathlib.Path]:
    """The .dat, its .rmc6f, and every data file the .dat names."""
    dat_path = pathlib.Path(dat_path)
    out = [dat_path, pathlib.Path(cfg_path) if cfg_path else dat_path.with_suffix(".rmc6f")]
    for b in DatFile.read(dat_path).data_blocks():
        name = b["keys"].get("FILENAME")
        if name:
            out.append(dat_path.parent / name)
    return out


def make_working_copy(dat_path, parent, label: str = "", cfg_path=None,
                      extra_files=(), note: str = "") -> pathlib.Path:
    """Copy the run files into a new folder; return the folder. Never overwrites."""
    dat_path = pathlib.Path(dat_path)
    files = files_for_run(dat_path, cfg_path)
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError("these files are needed but missing:\n" + "\n".join(missing))
    cfg = read_rmc6f(files[1])
    folder = next_folder(parent, system_name(cfg), label)
    folder.mkdir(parents=True, exist_ok=False)
    record = []
    targets = {files[0]: dat_path.name, files[1]: dat_path.stem + ".rmc6f"}  # keep the pair
    for f in list(files) + [pathlib.Path(x) for x in extra_files]:
        name = targets.get(f, f.name)
        if (folder / name).exists():
            continue
        shutil.copy2(f, folder / name)
        record.append({"name": name, "source": str(f.resolve()), "bytes": f.stat().st_size,
                       "sha256": _sha256(f)})
    info = {
        "made": datetime.datetime.now().isoformat(timespec="seconds"),
        "made_by": getpass.getuser(),
        "system": system_name(cfg),
        "label": clean_label(label),
        "note": note,
        "copied_from": str(dat_path.parent.resolve()),
        "files": record,
    }
    (folder / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n")
    return folder


def working_copy_info(folder) -> dict | None:
    """The record if `folder` is a working copy made by this tool, else None."""
    p = pathlib.Path(folder) / INFO_FILE
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {"made": "?", "copied_from": "?"}
    return None


def is_original(path) -> bool:
    """True when a file is NOT inside a working copy, i.e. may be an original."""
    p = pathlib.Path(path)
    return working_copy_info(p.parent if p.suffix else p) is None
