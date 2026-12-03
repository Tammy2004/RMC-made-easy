"""Shared pieces for the GUI: project state, background worker, page base class,
file pickers, and an embedded matplotlib canvas."""
from __future__ import annotations

import pathlib
import traceback

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtCore import QObject, QSettings, Qt, QThread, Signal, Slot  # noqa: E402
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,  # noqa: E402
                               QMessageBox, QPlainTextEdit, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

ORG, APP = "RMCTools", "RMC Workflow"


# ------------------------------------------------------------------ project
class Project(QObject):
    """Paths shared by every step. Saved between sessions."""
    changed = Signal()
    log = Signal(str)

    KEYS = ("work_dir", "dat", "rmc6f", "dr", "setup", "owner")

    def __init__(self):
        super().__init__()
        self.s = QSettings(ORG, APP)
        for k in self.KEYS:
            setattr(self, k, self.s.value(k, "") or "")

    def set(self, **kw):
        for k, v in kw.items():
            setattr(self, k, str(v) if v else "")
            self.s.setValue(k, getattr(self, k))
        self.changed.emit()

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.KEYS}

    def load_dict(self, d: dict):
        self.set(**{k: d.get(k, "") for k in self.KEYS})

    def path(self, key) -> pathlib.Path | None:
        v = getattr(self, key, "")
        return pathlib.Path(v) if v else None

    def env(self):
        from rmctools.env import setup_env
        return setup_env(self.setup or None)


# ------------------------------------------------------------------ worker
class Worker(QObject):
    """Runs fn(*args, progress=cb) in a thread. Emits done(result) or failed(text)."""
    done = Signal(object)
    failed = Signal(str)
    progress = Signal(object)

    def __init__(self, fn, *args, wants_progress=False, **kw):
        super().__init__()
        self.fn, self.args, self.kw, self.wants_progress = fn, args, kw, wants_progress

    def run(self):
        try:
            if self.wants_progress:
                self.kw["progress"] = lambda *a: self.progress.emit(a)
            self.done.emit(self.fn(*self.args, **self.kw))
        except Exception as exc:  # shown to the user, not swallowed
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=4)}")


class _Relay(QObject):
    """Lives in the GUI thread; receives worker signals (queued) and calls the
    Python callbacks there, so widgets are only touched from the GUI thread."""

    def __init__(self, owner, busy, thread, on_done, on_fail, on_progress):
        super().__init__(owner)
        self.owner, self.busy, self.thread = owner, busy, thread
        self.cb_done, self.cb_fail, self.cb_prog = on_done, on_fail, on_progress

    def _finish(self):
        for w in self.busy:
            w.setEnabled(True)
        self.thread.quit()

    @Slot(object)
    def done(self, r):
        self._finish()
        if self.cb_done:
            self.cb_done(r)

    @Slot(str)
    def failed(self, msg):
        self._finish()
        (self.cb_fail or (lambda m: error(self.owner, m)))(msg)

    @Slot(object)
    def progress(self, a):
        if self.cb_prog:
            self.cb_prog(*a)


def run_in_thread(owner: QWidget, fn, *args, on_done=None, on_fail=None,
                  on_progress=None, busy: list[QWidget] = (), **kw):
    """Start fn in a background thread; disables `busy` widgets until it ends."""
    thread = QThread(owner)
    worker = Worker(fn, *args, wants_progress=on_progress is not None, **kw)
    worker.moveToThread(thread)
    for w in busy:
        w.setEnabled(False)
    relay = _Relay(owner, list(busy), thread, on_done, on_fail, on_progress)
    worker.done.connect(relay.done, Qt.QueuedConnection)
    worker.failed.connect(relay.failed, Qt.QueuedConnection)
    worker.progress.connect(relay.progress, Qt.QueuedConnection)
    thread.started.connect(worker.run)
    thread.finished.connect(worker.deleteLater)
    thread.finished.connect(relay.deleteLater)
    owner._threads = [t for t in getattr(owner, "_threads", []) if t[0].isRunning()] + [(thread, worker, relay)]
    thread.start()
    return thread


def error(parent, msg: str):
    first, _, rest = msg.partition("\n\n")
    box = QMessageBox(QMessageBox.Warning, "Something went wrong", first, parent=parent)
    if rest:
        box.setDetailedText(rest)
    box.exec()


# ------------------------------------------------------------------ widgets
class FileField(QWidget):
    """Line edit + Browse button. mode: open | save | dir."""
    changed = Signal(str)

    def __init__(self, filt="All files (*)", mode="open", placeholder=""):
        super().__init__()
        self.filt, self.mode = filt, mode
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        b = QPushButton("Browse…")
        b.clicked.connect(self.browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(b)
        self.edit.editingFinished.connect(lambda: self.changed.emit(self.text()))

    def browse(self):
        s = QSettings(ORG, APP)
        start = self.text() or s.value("last_dir", "") or str(pathlib.Path.home())
        if self.mode == "dir":
            p = QFileDialog.getExistingDirectory(self, "Choose folder", start)
        elif self.mode == "save":
            p, _ = QFileDialog.getSaveFileName(self, "Save as", start, self.filt)
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Choose file", start, self.filt)
        if p:
            s.setValue("last_dir", p if self.mode == "dir" else str(pathlib.Path(p).parent))
            self.setText(p)
            self.changed.emit(p)

    def text(self):
        return self.edit.text().strip()

    def setText(self, t):
        self.edit.setText(str(t or ""))


class PlotArea(QWidget):
    """A matplotlib plot with its toolbar, plus 'Open in window' for a large,
    resizable view (the plot moves into the window and comes back when closed)."""

    def __init__(self, height=4.0):
        super().__init__()
        self.fig = Figure(figsize=(7, height), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(int(height * 95))
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.addSeparator()
        self.pop_action = self.toolbar.addAction("⤢ Open in window", self.pop_out)
        self.pop_action.setToolTip("Show this plot in its own resizable window")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.addWidget(self.toolbar)
        self.lay.addWidget(self.canvas)
        self.placeholder = QLabel("The plot is open in a separate window. Close that window "
                                  "to bring it back here.")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.hide()
        self.lay.addWidget(self.placeholder)
        self.dialog = None

    def new(self, nrows=1, ncols=1, **kw):
        self.fig.clear()
        return self.fig.subplots(nrows, ncols, **kw)

    def draw(self):
        self.canvas.draw_idle()

    def reveal(self):
        """Scroll the page so the whole plot is in view (after a run finishes)."""
        p = self.parentWidget()
        while p is not None and not isinstance(p, QScrollArea):
            p = p.parentWidget()
        if p is not None and self.dialog is None:
            p.ensureWidgetVisible(self.canvas, 0, 10)
            # also try to show the toolbar above it
            p.ensureWidgetVisible(self.toolbar, 0, 0)

    def pop_out(self):
        from PySide6.QtWidgets import QDialog
        if self.dialog is not None:
            self.dialog.raise_()
            return
        d = QDialog(self.window())
        d.setWindowTitle(self.window().windowTitle() + " — plot")
        d.setWindowFlags(d.windowFlags() | Qt.WindowMaximizeButtonHint | Qt.WindowMinimizeButtonHint)
        lay = QVBoxLayout(d)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        self.pop_action.setVisible(False)
        self.placeholder.show()
        self.setMinimumHeight(60)
        scr = self.screen().availableGeometry()
        d.resize(int(scr.width() * 0.7), int(scr.height() * 0.7))
        d.finished.connect(self._pop_in)
        self.dialog = d
        d.show()

    def _pop_in(self, *_):
        self.placeholder.hide()
        self.lay.insertWidget(0, self.toolbar)
        self.lay.insertWidget(1, self.canvas)
        self.pop_action.setVisible(True)
        self.setMinimumHeight(0)
        self.dialog.deleteLater()
        self.dialog = None
        self.canvas.draw_idle()


def explain(text: str) -> QLabel:
    """The 'what this step does' box at the top of each page."""
    lab = QLabel(text)
    lab.setWordWrap(True)
    lab.setTextFormat(Qt.RichText)
    lab.setOpenExternalLinks(True)
    lab.setObjectName("explain")
    return lab


def hline():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setFrameShadow(QFrame.Sunken)
    return f


class StepPage(QWidget):
    """Base page: title, explanation, scrollable body, and a log box."""
    title = "Step"
    short = ""
    intro = ""

    def __init__(self, project: Project):
        super().__init__()
        self.project = project
        outer = QVBoxLayout(self)
        head = QHBoxLayout()
        t = QLabel(self.title)
        t.setObjectName("title")
        head.addWidget(t, 1)
        from PySide6.QtWidgets import QToolButton
        self.intro_btn = QToolButton()
        self.intro_btn.setCheckable(True)
        self.intro_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.intro_btn.toggled.connect(self._show_intro)
        head.addWidget(self.intro_btn)
        outer.addLayout(head)
        # the explanation scrolls with the page, so plots get the full height
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        self.body = QVBoxLayout(body)
        self.body.setContentsMargins(0, 0, 6, 0)
        self.intro_label = explain(self.intro)
        self.body.addWidget(self.intro_label)
        self.scroll.setWidget(body)
        outer.addWidget(self.scroll, 1)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumHeight(72)
        self.logbox.setPlaceholderText("Messages from this step appear here.")
        outer.addWidget(self.logbox)
        self.build()

    def build(self):
        pass

    # ---- remembering fields: pages list widgets in self.persist = {name: widget};
    # anything more complex (tables) goes through get_extra / set_extra.
    persist: dict = {}

    def get_extra(self) -> dict:
        return {}

    def set_extra(self, d: dict):
        pass

    def collect(self) -> dict:
        from .state import get_value
        out = {k: get_value(w) for k, w in self.persist.items()}
        try:
            extra = self.get_extra()
        except Exception:
            extra = {}
        if extra:
            out["_extra"] = extra
        return out

    def apply(self, d: dict):
        from .state import set_value
        for k, w in self.persist.items():
            if k in d:
                try:
                    set_value(w, d[k])
                except Exception as exc:
                    self.say(f"Could not restore {k}: {exc}")
        if d.get("_extra"):
            try:
                self.set_extra(d["_extra"])
            except Exception as exc:
                self.say(f"Could not restore tables: {exc}")

    def refresh(self):
        """Called whenever the page is shown or project paths change."""

    def _show_intro(self, on: bool):
        self.intro_label.setVisible(on)
        self.intro_btn.setText("Hide explanation" if on else "Show explanation")
        self.intro_btn.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        QSettings(ORG, APP).setValue("show_intro", on)

    def say(self, msg: str):
        self.logbox.appendPlainText(msg)
        self.project.log.emit(f"[{self.title}] {msg}")

    def showEvent(self, e):
        on = str(QSettings(ORG, APP).value("show_intro", True)).lower() not in ("false", "0")
        self.intro_btn.setChecked(on)
        self._show_intro(on)
        self.refresh()
        super().showEvent(e)


STYLE = """
QLabel#title { font-size: 18px; font-weight: 600; margin: 2px 0 4px 0; }
QLabel#explain { background: palette(alternate-base); border: 1px solid palette(mid);
                 border-radius: 6px; padding: 8px 10px; }
QListWidget#steps { font-size: 13px; }
QListWidget#steps::item { padding: 7px 6px; }
QGroupBox { font-weight: 600; margin-top: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 6px; padding: 0 3px; }
"""
