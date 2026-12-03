"""Steps 1–2: project files and programs; checking the run files."""
from __future__ import annotations

import pathlib

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem)

from rmctools import workspace
from rmctools.checker import apply_fix, check_run, describe_fix
from rmctools.datfile import DatFile
from rmctools.env import find_program
from rmctools.rmc6f import read_rmc6f

from .common import FileField, StepPage, run_in_thread


class SetupPage(StepPage):
    title = "1. Project and programs"
    short = "1  Project & programs"
    intro = (
        "Choose the three files an RMCProfile run needs, and tell the app where RMCProfile is."
        "<ul style='margin:4px 0 0 -20px'>"
        "<li><b>.dat</b> – the instructions: run length, moves, which data to fit and how.</li>"
        "<li><b>.rmc6f</b> – the atomic configuration (the box of atoms). RMCProfile looks for the "
        "one with the same name as the .dat.</li>"
        "<li><b>.dr</b> – the D(r) data to fit (for synthetic studies, a calculated pattern).</li>"
        "</ul>Picking the .dat fills in the other two from its contents. These paths are used by "
        "every later step and remembered next time.<br>"
        "<b>Working copy</b>: before changing anything, copy the files into a new folder named "
        "<code>System_label_YYYYMMDD_NN</code> (e.g. <code>Ni66Cr33_qdamp-study_20261203_01</code>). "
        "The app then works only in that folder, and every file it writes (fixes, targets, Monte Carlo "
        "boxes, sweeps) goes there, so your originals are never touched. A record of where each "
        "file came from, with checksums, is kept in <code>working_copy.json</code>.")

    def build(self):
        g = QGroupBox("Run files")
        f = QFormLayout(g)
        self.dat = FileField("RMCProfile input (*.dat);;All files (*)")
        self.cfg = FileField("Configuration (*.rmc6f);;All files (*)")
        self.dr = FileField("Data (*.dr *.gr *.csv);;All files (*)")
        f.addRow(".dat file", self.dat)
        f.addRow(".rmc6f file", self.cfg)
        f.addRow(".dr data file", self.dr)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        f.addRow("", self.summary)
        self.body.addWidget(g)

        g3 = QGroupBox("Working copy (keeps your originals untouched)")
        f3 = QFormLayout(g3)
        self.wc_state = QLabel()
        self.wc_state.setWordWrap(True)
        self.wc_state.setTextFormat(Qt.RichText)
        f3.addRow(self.wc_state)
        self.wc_label = QLineEdit()
        self.wc_label.setPlaceholderText("short description, e.g. qdamp-study")
        f3.addRow("Study label", self.wc_label)
        self.wc_parent = FileField(mode="dir")
        f3.addRow("Create it in", self.wc_parent)
        self.wc_preview = QLabel()
        f3.addRow("Folder name", self.wc_preview)
        r3 = QHBoxLayout()
        self.wc_btn = QPushButton("Make working copy and switch to it")
        self.wc_btn.clicked.connect(self.make_copy)
        r3.addWidget(self.wc_btn)
        r3.addStretch()
        f3.addRow(r3)
        self.body.addWidget(g3)
        self.wc_label.textChanged.connect(lambda _: self.update_copy_box())
        self.wc_parent.changed.connect(lambda _: self.update_copy_box())
        self.wc_parent.edit.textChanged.connect(lambda _: self.update_copy_box())

        g2 = QGroupBox("RMCProfile")
        f2 = QFormLayout(g2)
        self.setup = FileField("Setup script (*.bat *.sh);;All files (*)",
                               placeholder=r"e.g. C:\...\RMCProfile_package\RMCProfile_setup.bat")
        f2.addRow("Setup script", self.setup)
        self.owner = QLineEdit()
        f2.addRow("Your name (file metadata)", self.owner)
        row = QHBoxLayout()
        self.test_btn = QPushButton("Find rmcprofile and gaussdist")
        self.test_btn.clicked.connect(self.test_programs)
        row.addWidget(self.test_btn)
        row.addStretch()
        f2.addRow("", row)
        self.prog = QLabel()
        self.prog.setWordWrap(True)
        f2.addRow("", self.prog)
        self.body.addWidget(g2)
        self.body.addStretch()
        self.persist = {"copy_label": self.wc_label, "copy_parent": self.wc_parent}

        self.dat.changed.connect(self.dat_chosen)
        self.cfg.changed.connect(lambda p: (self.project.set(rmc6f=p), self.describe()))
        self.dr.changed.connect(lambda p: self.project.set(dr=p))
        self.setup.changed.connect(lambda p: self.project.set(setup=p))
        self.owner.editingFinished.connect(lambda: self.project.set(owner=self.owner.text()))

    def refresh(self):
        p = self.project
        self.dat.setText(p.dat)
        self.cfg.setText(p.rmc6f)
        self.dr.setText(p.dr)
        self.setup.setText(p.setup)
        self.owner.setText(p.owner)
        self.describe()
        self.update_copy_box()

    # ------------------------------------------------------------ working copy
    def update_copy_box(self):
        dat = self.project.path("dat")
        if not dat:
            self.wc_state.setText("Choose a .dat first.")
            self.wc_btn.setEnabled(False)
            self.wc_preview.setText("")
            return
        info = workspace.working_copy_info(dat.parent)
        if info:
            self.wc_state.setText(
                f"<span style='color:#1a7f37;font-weight:600'>✔ Working copy.</span> "
                f"Made {info.get('made', '?').replace('T', ' ')} from "
                f"<code>{info.get('copied_from', '?')}</code>. Edits and new files stay in "
                f"<code>{dat.parent.name}</code>. You can make another copy from here too.")
        else:
            self.wc_state.setText(
                "<span style='color:#b35900;font-weight:600'>⚠ These look like your original "
                "files.</span> Nothing has been changed, but fixes and new files would be written "
                "next to them. Make a working copy first.")
        if not self.wc_parent.text():
            # default: next to the folder the originals are in
            src = pathlib.Path((info or {}).get("copied_from") or dat.parent)
            self.wc_parent.setText(src.parent)
        try:
            cfg = read_rmc6f(self.project.path("rmc6f") or dat.with_suffix(".rmc6f"))
            nxt = workspace.next_folder(self.wc_parent.text(), workspace.system_name(cfg),
                                        self.wc_label.text())
            self.wc_preview.setText(f"<b>{nxt.name}</b>")
            self.wc_btn.setEnabled(True)
        except Exception as exc:
            self.wc_preview.setText(f"<span style='color:#b00'>{exc}</span>")
            self.wc_btn.setEnabled(False)

    def make_copy(self):
        p = self.project
        extra = []
        try:
            folder = workspace.make_working_copy(p.dat, self.wc_parent.text(), self.wc_label.text(),
                                                 cfg_path=p.rmc6f or None, extra_files=extra)
        except Exception as exc:
            from .common import error
            error(self, f"Could not make the working copy: {exc}")
            return
        dat = folder / pathlib.Path(p.dat).name
        self.dat.setText(dat)
        self.dat_chosen(str(dat))
        self.say(f"Made working copy {folder} and switched to it. Your originals were not changed.")
        win = self.window()
        if hasattr(win, "_write"):          # keep a project file with the copy
            win._write(folder / f"{folder.name}.rmcproj")
            self.say(f"Saved project file {folder.name}.rmcproj in the working copy.")
        self.update_copy_box()

    def dat_chosen(self, path):
        path = pathlib.Path(path)
        kw = {"dat": path, "work_dir": path.parent}
        cfg = path.with_suffix(".rmc6f")
        if cfg.exists():
            kw["rmc6f"] = cfg
            self.cfg.setText(cfg)
        try:
            blocks = DatFile.read(path).data_blocks()
            name = blocks[0]["keys"].get("FILENAME") if blocks else None
            if name and (path.parent / name).exists():
                kw["dr"] = path.parent / name
                self.dr.setText(path.parent / name)
        except Exception as exc:
            self.say(f"Could not read {path.name}: {exc}")
        self.project.set(**kw)
        self.describe()
        self.update_copy_box()

    def describe(self):
        p = self.project.path("rmc6f")
        if not p or not p.exists():
            self.summary.setText("")
            return
        try:
            c = read_rmc6f(p)
            a = c.lattice_parameter[0]
            self.summary.setText(
                f"{c.n_atoms} atoms: " + ", ".join(f"{n} {l}" for l, n in zip(c.labels, c.counts))
                + f" · {c.supercell[0]}×{c.supercell[1]}×{c.supercell[2]} cells, a = {a:.4f} Å"
                + f" · box {c.cell[0]:.2f} Å, so PDFs are valid to r = {c.half_box:.2f} Å (half the box)")
        except Exception as exc:
            self.summary.setText(f"<span style='color:#b00'>Cannot read configuration: {exc}</span>")

    def test_programs(self):
        def find():
            env = self.project.env()
            return [find_program(n, env) for n in ("rmcprofile", "gaussdist")]
        run_in_thread(self, find, busy=[self.test_btn],
                      on_done=lambda r: self.prog.setText("Found:<br>" + "<br>".join(r)),
                      on_fail=lambda e: self.prog.setText(
                          "<span style='color:#b00'>" + e.split("\n\n")[0] + "</span>"))


LEVEL_COLOUR = {"error": QColor("#f8d0d0"), "warning": QColor("#fbe8c0"), "info": QColor("#dde8f6")}


class CheckPage(StepPage):
    title = "2. Check the run files"
    short = "2  Check run files"
    intro = (
        "Looks for mistakes before anything is run: values that make RMCProfile stall or fail "
        "(e.g. ITERATION_LIMIT ≤ 0, swap probability above 1), and mismatches <i>between</i> files "
        "(atom types, data length, fitting past half the box, a data file that isn't there). "
        "<b>Errors</b> will break the run, <b>warnings</b> are probably mistakes, <b>info</b> is worth "
        "knowing.<br>Below, every keyword in the .dat is listed; edit a value and press "
        "<i>Save a copy</i> (your original is not changed). Each change is read back to make sure it took.")

    def build(self):
        row = QHBoxLayout()
        row.addWidget(QLabel("Job wall time (minutes, for time-limit notes):"))
        self.wall = QSpinBox()
        self.wall.setRange(0, 100000)
        self.wall.setValue(2880)
        row.addWidget(self.wall)
        self.run_btn = QPushButton("Run checks")
        self.run_btn.clicked.connect(self.run_checks)
        row.addWidget(self.run_btn)
        row.addStretch()
        self.body.addLayout(row)

        self.issues = QTableWidget(0, 3)
        self.issues.setHorizontalHeaderLabels(["Level", "What was found", ""])
        self.issues.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.issues.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.issues.verticalHeader().hide()
        self.issues.setWordWrap(True)
        self.issues.setMinimumHeight(170)
        self.body.addWidget(self.issues)

        g = QGroupBox(".dat keywords")
        lay = QFormLayout(g)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Block", "Keyword", "Value"])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(260)
        lay.addRow(self.table)
        r2 = QHBoxLayout()
        self.save_btn = QPushButton("Save a copy…")
        self.save_btn.clicked.connect(self.save_copy)
        r2.addWidget(self.save_btn)
        r2.addStretch()
        lay.addRow(r2)
        self.body.addWidget(g)
        self.persist = {"wall_time_min": self.wall}

    def refresh(self):
        self.load_table()

    def load_table(self):
        p = self.project.path("dat")
        self.table.setRowCount(0)
        if not p or not p.exists():
            return
        self._dat = DatFile.read(p)
        for e in self._dat.entries():
            r = self.table.rowCount()
            self.table.insertRow(r)
            for c, v in enumerate([e.section or "", e.key, e.value]):
                it = QTableWidgetItem(v)
                if c < 2:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(r, c, it)

    def run_checks(self):
        dat = self.project.path("dat")
        if not dat:
            self.say("Choose a .dat file in step 1 first.")
            return
        run_in_thread(self, check_run, dat, self.project.rmc6f or None, self.wall.value() or None,
                      busy=[self.run_btn], on_done=self.show_issues)

    def show_issues(self, issues):
        order = {"error": 0, "warning": 1, "info": 2}
        issues = sorted(issues, key=lambda i: order[i.level])
        self.issues.setRowCount(len(issues))
        self._issues = issues
        for r, i in enumerate(issues):
            if i.fix:
                b = QPushButton("Fix")
                b.setToolTip(describe_fix(i.fix))
                b.clicked.connect(lambda _=False, fx=i.fix: self.fix(fx))
                self.issues.setCellWidget(r, 2, b)
            else:
                self.issues.removeCellWidget(r, 2)
            for c, v in enumerate([i.level.upper(), i.message]):
                it = QTableWidgetItem(v)
                it.setBackground(LEVEL_COLOUR[i.level])
                it.setForeground(QColor("black"))
                self.issues.setItem(r, c, it)
        self.issues.resizeRowsToContents()
        n = {lv: sum(i.level == lv for i in issues) for lv in order}
        self.say(f"{n['error']} errors, {n['warning']} warnings, {n['info']} notes."
                 if issues else "No problems found.")

    def fix(self, fx):
        from PySide6.QtWidgets import QMessageBox
        dat = self.project.path("dat")
        if workspace.is_original(dat):
            r = QMessageBox.question(
                self, "These are your original files",
                f"This would {describe_fix(fx)}, changing a file in\n{dat.parent}\n\n"
                "That folder is not a working copy. Make one in step 1 first (recommended), "
                "or change the original anyway?",
                QMessageBox.Cancel | QMessageBox.Yes, QMessageBox.Cancel)
            if r != QMessageBox.Yes:
                self.say("Not changed. Make a working copy in step 1, then fix it there.")
                return
        try:
            self.say("Fixed: " + apply_fix(fx, dat))
        except Exception as exc:
            self.say(f"Could not fix: {exc}")
            return
        self.load_table()
        self.run_checks()

    def save_copy(self):
        from PySide6.QtWidgets import QFileDialog
        src = self.project.path("dat")
        if not src:
            return
        dest, _ = QFileDialog.getSaveFileName(self, "Save edited .dat",
                                              str(src.with_name(src.stem + "_edited.dat")),
                                              "RMCProfile input (*.dat)")
        if not dest:
            return
        d = DatFile.read(src)
        changed = []
        for r, e in enumerate(d.entries()):
            new = self.table.item(r, 2).text().strip()
            if new != e.value and e.value != "":
                d.set(e.key, new, e.section, unit_keep=False)
                changed.append(f"{e.key}: {e.value} → {new}")
        d.write(dest)
        self.say(f"Saved {pathlib.Path(dest).name}" + (": " + "; ".join(changed) if changed else
                                                       " (no changes)"))
        if pathlib.Path(dest).stem != src.stem:
            self.say("Note: RMCProfile pairs a .dat with the .rmc6f of the same name; "
                     "the sweep step copies files under the right names for you.")
