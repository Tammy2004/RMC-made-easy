"""RMC Workflow — desktop app. Run with:  python -m rmcgui   (from the rmc_toolkit folder).

Optionally pass a project file to open it:  python -m rmcgui my_study.rmcproj
"""
from __future__ import annotations

import json
import pathlib
import sys

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QDockWidget, QFileDialog, QListWidget, QMainWindow,
                               QMessageBox, QPlainTextEdit, QSplitter, QStackedWidget)

from . import state
from .common import APP, ORG, STYLE, FileField, Project
from .pages_inputs import CheckPage, SetupPage
from .pages_sro import SROPage
from .pages_sweep import AnalysisPage, SweepPage
from .pages_target import DisplacePage, TargetPage

PAGES = [SetupPage, CheckPage, SROPage, DisplacePage, TargetPage, SweepPage, AnalysisPage]
AUTOSAVE_MS = 20_000


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = QSettings(ORG, APP)
        self._fit_to_screen()
        self.project = Project()
        split = QSplitter()
        self.steps = QListWidget()
        self.steps.setObjectName("steps")
        self.stack = QStackedWidget()
        self.pages = [P(self.project) for P in PAGES]
        for p in self.pages:
            self.steps.addItem(p.short or p.title)
            self.stack.addWidget(p)
        self.steps.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.steps.setMinimumWidth(200)
        self.steps.setMaximumWidth(240)
        split.addWidget(self.steps)
        split.addWidget(self.stack)
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.dock = QDockWidget("Activity log", self)
        self.dock.setWidget(self.log)
        self.dock.setAllowedAreas(Qt.BottomDockWidgetArea)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.dock)
        self.dock.hide()
        self._build_menu()
        self.project.log.connect(self.log.appendPlainText)
        self.project.changed.connect(self.on_project_changed)

        # put every field back as it was last time
        self.project_file = self.settings.value("project_file", "") or ""
        self._saved_snapshot = None
        try:
            self.apply_all(json.loads(self.settings.value("fields", "{}") or "{}"))
        except Exception as exc:
            self.log.appendPlainText(f"Could not restore last session: {exc}")
        if self.project_file and pathlib.Path(self.project_file).exists():
            self._saved_snapshot = self._file_snapshot_or_none(self.project_file)
        self.steps.setCurrentRow(int(self.settings.value("step", 0) or 0))
        self.on_project_changed()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.autosave)
        self.timer.start(AUTOSAVE_MS)

    def _fit_to_screen(self):
        """Use the last size if it still fits; otherwise fill most of the screen."""
        geo = self.settings.value("window_geometry")
        if geo is not None and self.restoreGeometry(geo):
            avail = self.screen().availableGeometry()
            if avail.contains(self.frameGeometry()):
                return
        avail = QApplication.primaryScreen().availableGeometry()
        w = min(1300, int(avail.width() * 0.92))
        h = min(900, int(avail.height() * 0.90))
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)

    # ------------------------------------------------------------------ menu
    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        for text, key, fn in (("&New project", QKeySequence.New, self.new_project),
                              ("&Open project…", QKeySequence.Open, self.open_project_dialog)):
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(fn)
            m.addAction(a)
        self.recent_menu = m.addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self.fill_recent)
        m.addSeparator()
        for text, key, fn in (("&Save project", QKeySequence.Save, self.save_project),
                              ("Save project &as…", QKeySequence.SaveAs, self.save_project_as)):
            a = QAction(text, self)
            a.setShortcut(key)
            a.triggered.connect(fn)
            m.addAction(a)
        m.addSeparator()
        q = QAction("&Quit", self)
        q.setShortcut(QKeySequence.Quit)
        q.triggered.connect(self.close)
        m.addAction(q)
        v = self.menuBar().addMenu("&View")
        v.addAction("Activity log", self.dock.show)

    def fill_recent(self):
        self.recent_menu.clear()
        lst = state.recent_list(self.settings)
        if not lst:
            a = self.recent_menu.addAction("(none yet)")
            a.setEnabled(False)
            return
        for i, p in enumerate(lst, start=1):
            path = pathlib.Path(p)
            a = self.recent_menu.addAction(f"&{i}  {path.name}   —   {path.parent}")
            a.setEnabled(path.exists())
            a.triggered.connect(lambda _=False, p=p: self.open_project(p))
        self.recent_menu.addSeparator()
        self.recent_menu.addAction("Clear list",
                                   lambda: self.settings.setValue("recent_projects", []))

    # ----------------------------------------------------------- page fields
    def collect_all(self) -> dict:
        return {"project": self.project.as_dict(),
                "pages": {type(p).__name__: p.collect() for p in self.pages}}

    def apply_all(self, data: dict):
        if not data:
            return
        if "project" in data:
            self.project.load_dict(data["project"])
        for p in self.pages:
            d = data.get("pages", {}).get(type(p).__name__)
            if d:
                p.apply(d)
        for p in self.pages:
            p.refresh()

    def autosave(self):
        self.settings.setValue("window_geometry", self.saveGeometry())
        self.settings.setValue("fields", json.dumps(self.collect_all()))
        self.settings.setValue("step", self.steps.currentRow())
        self.settings.setValue("project_file", self.project_file)
        self.update_title()

    # --------------------------------------------------------- project files
    def _normal(self, data, path) -> str:
        """Same normalisation a save + reopen would apply, so comparisons are fair."""
        base = pathlib.Path(path).parent
        return json.dumps(state.absolutise(state.relativise(data, base), base), sort_keys=True)

    def _file_snapshot_or_none(self, path):
        try:
            return self._normal(state.read_project(path), path)
        except Exception:
            return None

    def dirty(self) -> bool:
        if not self.project_file:
            return False
        return self._normal(self.collect_all(), self.project_file) != self._saved_snapshot

    def update_title(self):
        if self.project_file:
            name = pathlib.Path(self.project_file).name + (" *" if self.dirty() else "")
        else:
            name = "unsaved project"
        self.setWindowTitle(f"RMC Workflow — {name}")

    def save_project(self) -> bool:
        if not self.project_file:
            return self.save_project_as()
        return self._write(self.project_file)

    def save_project_as(self) -> bool:
        start = pathlib.Path(self.project.work_dir or pathlib.Path.home())
        stem = self.project.path("dat").stem if self.project.dat else "rmc_study"
        p, _ = QFileDialog.getSaveFileName(self, "Save project", str(start / f"{stem}.rmcproj"),
                                           "RMC Workflow project (*.rmcproj)")
        return bool(p) and self._write(p)

    def _write(self, path) -> bool:
        try:
            out = state.write_project(path, self.collect_all())
        except Exception as exc:
            QMessageBox.warning(self, "Could not save", str(exc))
            return False
        self.project_file = str(out)
        self._saved_snapshot = self._file_snapshot_or_none(out)
        state.add_recent(self.settings, out)
        self.autosave()
        self.statusBar().showMessage(f"Saved {out}", 5000)
        return True

    def open_project_dialog(self):
        if not self.maybe_save():
            return
        start = self.project.work_dir or self.settings.value("last_dir", "") or str(pathlib.Path.home())
        p, _ = QFileDialog.getOpenFileName(self, "Open project", start,
                                           "RMC Workflow project (*.rmcproj)")
        if p:
            self.open_project(p, ask=False)

    def open_project(self, path, ask=True) -> bool:
        if ask and not self.maybe_save():
            return False
        path = pathlib.Path(path)
        try:
            data = state.read_project(path)
        except Exception as exc:
            state.remove_recent(self.settings, path)
            QMessageBox.warning(self, "Could not open project", f"{path}\n\n{exc}")
            return False
        self.apply_all(data)
        self.project_file = str(path.resolve())
        self._saved_snapshot = self._normal(self.collect_all(), self.project_file)
        state.add_recent(self.settings, path)
        self.autosave()
        missing = self.missing_files()
        if missing:
            QMessageBox.information(
                self, "Some files were not found",
                "These paths in the project don't exist on this computer. Choose them again "
                "(the rest of the project loaded):\n\n" + "\n".join(missing[:15]))
        self.statusBar().showMessage(f"Opened {path.name}", 5000)
        return True

    def missing_files(self) -> list[str]:
        out = []
        for k in ("dat", "rmc6f", "dr", "setup"):
            v = getattr(self.project, k)
            if v and not pathlib.Path(v).exists():
                out.append(f"step 1 {k}: {v}")
        for p in self.pages:
            for name, w in p.persist.items():
                if isinstance(w, FileField) and w.mode == "open" and w.text() \
                        and not pathlib.Path(w.text()).exists():
                    out.append(f"{' '.join(p.short.split())} – {name}: {w.text()}")
        return out

    def new_project(self):
        if not self.maybe_save():
            return
        self.project.load_dict({})
        for p in self.pages:
            for w in p.persist.values():
                if isinstance(w, FileField):
                    w.setText("")
        self.project_file = ""
        self._saved_snapshot = None
        self.steps.setCurrentRow(0)
        self.autosave()
        self.statusBar().showMessage("New project: choose the .dat in step 1. Numbers and HPC "
                                     "settings are kept from before.", 8000)

    def maybe_save(self) -> bool:
        """True if it's fine to continue (saved, discarded, or nothing to save)."""
        if not self.dirty():
            return True
        r = QMessageBox.question(
            self, "Save changes?",
            f"Save changes to {pathlib.Path(self.project_file).name} first?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if r == QMessageBox.Cancel:
            return False
        if r == QMessageBox.Save:
            return self.save_project()
        return True

    def closeEvent(self, e):
        if not self.maybe_save():
            e.ignore()
            return
        self.autosave()
        super().closeEvent(e)

    def on_project_changed(self):
        name = self.project.path("dat").name if self.project.dat else "no .dat chosen"
        self.statusBar().showMessage(f"Run files: {name}   ·   folder: {self.project.work_dir or '—'}")
        self.update_title()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("RMC Workflow")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = MainWindow()
    args = [a for a in sys.argv[1:] if a.endswith(".rmcproj")]
    if args:
        w.open_project(args[0], ask=False)
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
