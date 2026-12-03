"""Remembering what you typed: widget values, project files and recent projects.

Two places hold the same information:
  * the app's own settings (registry on Windows), autosaved, so reopening the
    app puts every field back as you left it;
  * an optional project file (*.rmcproj, plain JSON) in your working folder,
    so a study can be reopened, switched, moved or shared as one file.
Paths inside the project file's folder are stored relative to it, so the
folder can be moved or copied to another computer.
"""
from __future__ import annotations

import json
import os
import pathlib

from PySide6.QtWidgets import (QAbstractButton, QComboBox, QDoubleSpinBox, QLineEdit,
                               QSpinBox, QTabWidget)

FORMAT = "rmc-workflow-project"
VERSION = 1
REL = "{project}/"            # marks a path stored relative to the project file
MAX_RECENT = 8


# ------------------------------------------------------------ widget values
def get_value(w):
    from .common import FileField
    if isinstance(w, FileField):
        return w.text()
    if isinstance(w, QLineEdit):
        return w.text()
    if isinstance(w, (QSpinBox, QDoubleSpinBox)):
        return w.value()
    if isinstance(w, QAbstractButton) and w.isCheckable():
        return w.isChecked()
    if isinstance(w, QComboBox):
        return w.currentText()
    if isinstance(w, QTabWidget):
        return w.currentIndex()
    raise TypeError(f"don't know how to remember a {type(w).__name__}")


def set_value(w, v):
    from .common import FileField
    if v is None:
        return
    if isinstance(w, FileField):
        w.setText(v)
    elif isinstance(w, QLineEdit):
        w.setText(str(v))
    elif isinstance(w, QSpinBox):
        w.setMaximum(max(w.maximum(), int(v)))
        w.setValue(int(v))
    elif isinstance(w, QDoubleSpinBox):
        w.setValue(float(v))
    elif isinstance(w, QAbstractButton) and w.isCheckable():
        w.setChecked(bool(v))
    elif isinstance(w, QComboBox):
        i = w.findText(str(v))
        if i >= 0:
            w.setCurrentIndex(i)
        elif w.isEditable():
            w.setCurrentText(str(v))
    elif isinstance(w, QTabWidget):
        w.setCurrentIndex(int(v))


# ------------------------------------------------------------ path handling
def _walk(obj, fn):
    if isinstance(obj, dict):
        return {k: _walk(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_walk(v, fn) for v in obj]
    if isinstance(obj, str):
        return fn(obj)
    return obj


def relativise(data, base: pathlib.Path):
    base = base.resolve()

    def fn(s):
        if not s or len(s) > 1000 or "\n" in s:
            return s
        try:
            p = pathlib.Path(s)
            if p.is_absolute():
                rel = os.path.relpath(p.resolve(), base)
                if not rel.startswith(".."):
                    return REL + pathlib.PurePath(rel).as_posix()
        except (ValueError, OSError):   # e.g. a different drive on Windows
            pass
        return s
    return _walk(data, fn)


def absolutise(data, base: pathlib.Path):
    def fn(s):
        if s.startswith(REL):
            return str((base / s[len(REL):]).resolve())
        return s
    return _walk(data, fn)


# ------------------------------------------------------------ project files
def write_project(path, data: dict) -> pathlib.Path:
    path = pathlib.Path(path)
    if path.suffix != ".rmcproj":
        path = path.with_suffix(".rmcproj")
    body = {"format": FORMAT, "version": VERSION, **relativise(data, path.parent)}
    path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_project(path) -> dict:
    path = pathlib.Path(path)
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.get("format") != FORMAT:
        raise ValueError(f"{path.name} is not an RMC Workflow project file")
    return absolutise({k: v for k, v in body.items() if k not in ("format", "version")},
                      path.parent)


def recent_list(settings) -> list[str]:
    v = settings.value("recent_projects", [])
    if isinstance(v, str):
        v = [v]
    return [p for p in (v or []) if p]


def add_recent(settings, path):
    path = str(pathlib.Path(path).resolve())
    lst = [p for p in recent_list(settings) if p != path]
    settings.setValue("recent_projects", [path] + lst[:MAX_RECENT - 1])


def remove_recent(settings, path):
    settings.setValue("recent_projects", [p for p in recent_list(settings) if p != str(path)])
