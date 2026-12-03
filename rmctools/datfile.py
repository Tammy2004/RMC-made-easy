"""RMCProfile .dat (main input) file: parse, edit safely, check.

The file is kept as a list of lines so a re-written file is identical to the
original except for the values deliberately changed. Every change is read
back and verified, so a parameter can never be silently left at its old
value (the failure mode of the sed-based sbatch script).
"""
from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass


@dataclass
class Entry:
    line_no: int          # 0-based index into DatFile.lines
    section: str | None   # parent keyword for "> SUB" lines, else None
    key: str
    value: str


class DatFile:
    def __init__(self, text: str, path: pathlib.Path | None = None):
        # normalise Windows line endings (replaces the dos2unix step)
        self.lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        self.path = path

    @classmethod
    def read(cls, path) -> "DatFile":
        path = pathlib.Path(path)
        return cls(path.read_text(errors="replace"), path)

    # ------------------------------------------------------------- parsing
    def entries(self) -> list[Entry]:
        out, section = [], None
        for i, raw in enumerate(self.lines):
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            sub = s.startswith(">")
            body = s[1:].strip() if sub else s
            key, sep, val = body.partition("::")
            key = key.strip()
            if not sub:
                section = key
            out.append(Entry(i, section if sub else None, key, val.strip() if sep else ""))
        return out

    def find(self, key: str, section: str | None = None) -> list[Entry]:
        """Entries matching key. `section` limits sub-keys to one block,
        e.g. find('RESOLUTION_CORRECTION', 'NEUTRON_REAL_SPACE_DATA')."""
        key = key.upper()
        hits = [e for e in self.entries() if e.key.upper() == key]
        if section is not None:
            hits = [e for e in hits if (e.section or "").upper().startswith(section.upper())]
        return hits

    def get(self, key: str, section: str | None = None, default=None):
        hits = self.find(key, section)
        return hits[0].value if hits else default

    def get_float(self, key: str, section=None, default=None):
        v = self.get(key, section)
        if v is None or v == "":
            return default
        try:
            return float(v.split()[0])
        except ValueError:
            return default

    def flags(self) -> set[str]:
        return {e.key.upper() for e in self.entries() if e.section and e.section.upper() == "FLAGS"}

    def data_blocks(self) -> list[dict]:
        """Every *_DATA block (e.g. NEUTRON_REAL_SPACE_DATA :: 1) with its sub-keys."""
        blocks, cur = [], None
        for e in self.entries():
            if e.section is None:
                cur = None
                if e.key.upper().endswith("_DATA"):
                    cur = {"kind": e.key, "index": e.value, "keys": {}, "line_no": e.line_no}
                    blocks.append(cur)
            elif cur is not None and e.section == cur["kind"]:
                cur["keys"][e.key.upper()] = e.value
        return blocks

    # ------------------------------------------------------------- editing
    def set(self, key: str, value, section: str | None = None, unit_keep: bool = True) -> None:
        """Set an existing key, then verify it took. Raises if the key is
        missing or ambiguous, so a sweep can never run with a stale value."""
        hits = self.find(key, section)
        if not hits:
            raise KeyError(f"'{key}' not found in .dat" + (f" (section {section})" if section else ""))
        if len(hits) > 1:
            raise KeyError(f"'{key}' appears {len(hits)} times; give the section to choose one")
        e = hits[0]
        old = self.lines[e.line_no]
        indent = re.match(r"\s*", old).group(0)
        prefix = "> " if e.section else ""
        # keep a trailing unit word such as "Angstrom" or "MINUTES"
        tail = ""
        if unit_keep:
            parts = e.value.split()
            if len(parts) > 1 and not _is_number(parts[-1]):
                tail = " " + parts[-1]
        self.lines[e.line_no] = f"{indent}{prefix}{e.key} :: {value}{tail}"
        got = self.get(key, section)
        if got is None or got.split()[0] != str(value).split()[0]:
            raise RuntimeError(f"failed to set {key}: wrote {value!r}, read back {got!r}")

    def text(self) -> str:
        return "\n".join(self.lines)

    def write(self, path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.write_text(self.text())
        return path


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
