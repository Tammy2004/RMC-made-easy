"""Step 3: short-range order — measure Warren–Cowley parameters, set a target,
drive a configuration toward it by Monte Carlo, and look at Clapp configurations."""
from __future__ import annotations

import pathlib

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QProgressBar, QPushButton,
                               QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
                               QVBoxLayout, QWidget)

from rmctools import clapp, lattice, wc
from rmctools.rmc6f import read_rmc6f

from .common import FileField, PlotArea, StepPage, explain, run_in_thread


class SROPage(StepPage):
    title = "3. Short-range order (Warren–Cowley and Clapp)"
    short = "3  Short-range order"
    intro = (
        "<b>Warren–Cowley parameters</b> describe chemical order shell by shell: α<sub>AB</sub> = 0 "
        "is random, negative means A prefers B neighbours (ordering), positive means it avoids them "
        "(clustering). Work left to right: <b>measure</b> α in a configuration, turn it into a "
        "<b>target</b> (edit the numbers if you like), then let <b>Monte Carlo</b> swap atoms in "
        "another box until it has that order. <b>Clapp</b> looks at the 12 nearest neighbours of "
        "each atom and shows which local arrangements are more or less common than in a random alloy.")

    def build(self):
        self.tabs = QTabWidget()
        self.body.addWidget(self.tabs)
        self.tabs.addTab(self._measure_tab(), "a. Measure α")
        self.tabs.addTab(self._target_tab(), "b. Target")
        self.tabs.addTab(self._mc_tab(), "c. Monte Carlo")
        self.tabs.addTab(self._clapp_tab(), "d. Clapp")
        self.result = None
        self.persist = {
            "tab": self.tabs, "measure_cfg": self.m_cfg, "structure": self.m_struct,
            "shells": self.m_shells, "mc_cfg": self.mc_cfg, "mc_fit": self.mc_fit,
            "mc_moves": self.mc_moves, "mc_weight": self.mc_weight, "mc_seed": self.mc_seed,
            "mc_suffix": self.mc_suffix, "clapp_cfg": self.c_cfg, "clapp_centre": self.c_which}

    def get_extra(self):
        if self.t_labels is None:
            return {}
        rows = [[(self.t_table.item(s, c).text() if self.t_table.item(s, c) else "")
                 for c in range(self.t_table.columnCount())] for s in range(self.t_table.rowCount())]
        return {"target_labels": self.t_labels, "target_rows": rows}

    def set_extra(self, d):
        self.update_max_shell()
        if d.get("target_labels"):
            rows = d["target_rows"]
            T = len(d["target_labels"])
            self.load_target(d["target_labels"], np.zeros((len(rows), T, T)))
            for s, row in enumerate(rows):
                for c, v in enumerate(row):
                    if self.t_table.item(s, c):
                        self.t_table.item(s, c).setText(v)

    # ------------------------------------------------------------- measure
    def _measure_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        f = QFormLayout()
        self.m_cfg = FileField("Configuration (*.rmc6f)")
        f.addRow("Configuration", self.m_cfg)
        row = QHBoxLayout()
        self.m_struct = QComboBox()
        self.m_struct.addItems(["auto-detect", "fcc", "bcc"])
        self.m_shells = QSpinBox()
        self.m_shells.setRange(1, 60)
        self.m_shells.setValue(5)
        self.m_max = QLabel()
        row.addWidget(QLabel("Structure"))
        row.addWidget(self.m_struct)
        row.addSpacing(14)
        row.addWidget(QLabel("Shells"))
        row.addWidget(self.m_shells)
        row.addWidget(self.m_max)
        row.addStretch()
        f.addRow(row)
        lay.addLayout(f)
        b = QHBoxLayout()
        self.m_run = QPushButton("Calculate α")
        self.m_run.clicked.connect(self.measure)
        self.m_save = QPushButton("Save _WC.dat")
        self.m_save.clicked.connect(self.save_wc)
        self.m_save.setEnabled(False)
        self.m_to_target = QPushButton("Use as target →")
        self.m_to_target.clicked.connect(self.to_target)
        self.m_to_target.setEnabled(False)
        for x in (self.m_run, self.m_save, self.m_to_target):
            b.addWidget(x)
        b.addStretch()
        lay.addLayout(b)
        self.m_table = QTableWidget()
        self.m_table.setMaximumHeight(200)
        lay.addWidget(self.m_table)
        self.m_plot = PlotArea(3.4)
        lay.addWidget(self.m_plot)
        self.m_cfg.changed.connect(self.update_max_shell)
        self.m_struct.currentIndexChanged.connect(lambda _: self.update_max_shell())
        return w

    def refresh(self):
        if not self.m_cfg.text() and self.project.rmc6f:
            self.m_cfg.setText(self.project.rmc6f)
            self.update_max_shell()
        if not self.mc_cfg.text() and self.project.rmc6f:
            self.mc_cfg.setText(self.project.rmc6f)
        if not self.c_cfg.text() and self.project.rmc6f:
            self.c_cfg.setText(self.project.rmc6f)

    def _structure(self, cfg):
        s = self.m_struct.currentText()
        return lattice.detect_structure(cfg) if s == "auto-detect" else s

    def update_max_shell(self):
        try:
            cfg = read_rmc6f(self.m_cfg.text())
            s = self._structure(cfg)
            if s is None:
                self.m_max.setText("could not detect fcc/bcc — choose one")
                return
            m = lattice.max_shell(s, cfg.supercell)
            self.m_shells.setMaximum(m)
            self.m_max.setText(f"({s}: up to {m} shells fit in this box)")
        except Exception as exc:
            self.m_max.setText(f"<span style='color:#b00'>{exc}</span>")

    def measure(self):
        path = self.m_cfg.text()

        def job():
            cfg = read_rmc6f(path)
            return cfg, wc.calculate(cfg, self.m_shells.value(), self._structure(cfg))
        run_in_thread(self, job, busy=[self.m_run], on_done=self.show_measure)

    def show_measure(self, out):
        self.cfg_measured, self.result = out
        r = self.result
        pairs = [(i, j, n) for i, j, n in r.pair_names(cross_only=True) if j > i]
        self.m_table.setColumnCount(len(pairs) + 2)
        self.m_table.setHorizontalHeaderLabels(["Shell", "r / a"] + [f"α {n}" for _, _, n in pairs])
        self.m_table.setRowCount(len(r.alpha))
        dist = lattice.shell_distances(r.structure, self.cfg_measured.supercell, len(r.alpha))
        for s in range(len(r.alpha)):
            vals = [str(s + 1), f"{dist[s]:.3f}"] + [f"{r.alpha[s, i, j]:+.4f}" for i, j, _ in pairs]
            for c, v in enumerate(vals):
                self.m_table.setItem(s, c, QTableWidgetItem(v))
        self.m_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        ax = self.m_plot.new()
        wc.plot_wc(r, ax=ax)
        ax.set_title(pathlib.Path(self.m_cfg.text()).name)
        self.m_plot.draw()
        self.m_plot.reveal()
        self.m_save.setEnabled(True)
        self.m_to_target.setEnabled(True)
        self.say(f"α calculated for {len(r.alpha)} shells ({r.structure}). Shell sizes: {r.shell_sizes}.")

    def out_dir(self) -> pathlib.Path:
        """Where this step writes files: the project's working folder."""
        return pathlib.Path(self.project.work_dir or pathlib.Path(self.m_cfg.text()).parent)

    def save_wc(self):
        p = wc.write_wc_dat(self.result, self.cfg_measured,
                            self.out_dir() / f"{self.cfg_measured.stem}_WC.dat")
        self.say(f"Saved {p}")

    def to_target(self):
        self.load_target(self.result.labels, self.result.alpha)
        self.tabs.setCurrentIndex(1)

    # -------------------------------------------------------------- target
    def _target_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(explain(
            "The fit target for Monte Carlo: one α per shell for each pair of <i>different</i> "
            "elements. Same-element terms are not fitted (they are defined differently in the binary "
            "and multicomponent conventions). Edit any value, leave a cell empty to not fit it. "
            "AB and BA are kept equal."))
        b = QHBoxLayout()
        self.t_load = QPushButton("Load fit file…")
        self.t_load.clicked.connect(self.load_fit_file)
        self.t_random = QPushButton("Random alloy (all 0)")
        self.t_random.clicked.connect(lambda: self.load_target(self._labels_for_new(), None))
        self.t_save = QPushButton("Save fit file…")
        self.t_save.clicked.connect(self.save_fit)
        for x in (self.t_load, self.t_random, self.t_save):
            b.addWidget(x)
        b.addStretch()
        lay.addLayout(b)
        self.t_table = QTableWidget()
        lay.addWidget(self.t_table)
        self.t_labels = None
        return w

    def _labels_for_new(self):
        cfg = read_rmc6f(self.m_cfg.text() or self.project.rmc6f)
        self.t_nshell = self.m_shells.value()
        return cfg.labels

    def load_target(self, labels, alpha):
        self.t_labels = list(labels)
        T = len(labels)
        S = len(alpha) if alpha is not None else self.m_shells.value()
        self.t_pairs = [(i, j) for i in range(T) for j in range(i + 1, T)]
        self.t_table.setColumnCount(len(self.t_pairs))
        self.t_table.setHorizontalHeaderLabels([f"α {labels[i]}{labels[j]}" for i, j in self.t_pairs])
        self.t_table.setRowCount(S)
        self.t_table.setVerticalHeaderLabels([f"Shell {s + 1}" for s in range(S)])
        for s in range(S):
            for c, (i, j) in enumerate(self.t_pairs):
                v = 0.0 if alpha is None else alpha[s, i, j]
                self.t_table.setItem(s, c, QTableWidgetItem(f"{v:.6f}"))
        self.t_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

    def target_arrays(self):
        T, S = len(self.t_labels), self.t_table.rowCount()
        tgt = np.zeros((S, T, T))
        mask = np.zeros((S, T, T), bool)
        for s in range(S):
            for c, (i, j) in enumerate(self.t_pairs):
                txt = (self.t_table.item(s, c).text() if self.t_table.item(s, c) else "").strip()
                if txt:
                    tgt[s, i, j] = tgt[s, j, i] = float(txt)
                    mask[s, i, j] = mask[s, j, i] = True
        return tgt, mask

    def save_fit(self, path=None):
        from PySide6.QtWidgets import QFileDialog
        if self.t_labels is None:
            self.say("Make a target first (measure α and press 'Use as target', or 'Random alloy').")
            return None
        if not path:
            start = pathlib.Path(self.project.work_dir or ".") / "target_fit.txt"
            path, _ = QFileDialog.getSaveFileName(self, "Save fit file", str(start), "Text (*.txt)")
            if not path:
                return None
        tgt, mask = self.target_arrays()
        wc.write_fit(path, self.t_labels, tgt, mask)
        self.mc_fit.setText(path)
        self.say(f"Saved fit target {path}")
        return path

    def load_fit_file(self):
        from PySide6.QtWidgets import QFileDialog
        p, _ = QFileDialog.getOpenFileName(self, "Fit file", self.project.work_dir, "Text (*.txt)")
        if not p:
            return
        labels = self._labels_for_new()
        tgt, mask = wc.read_fit(p, len(labels))
        tgt = np.where(mask, tgt, np.nan)
        self.load_target(labels, np.nan_to_num(tgt))
        for s in range(len(tgt)):
            for c, (i, j) in enumerate(self.t_pairs):
                if not mask[s, i, j]:
                    self.t_table.item(s, c).setText("")
        self.mc_fit.setText(p)

    # ------------------------------------------------------------------ MC
    def _mc_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(explain(
            "Swaps pairs of unlike atoms and keeps a swap when it brings α closer to the target "
            "(occasionally keeping a worse one, so it doesn't get stuck). Positions don't change, only "
            "which element sits where. The number of shells comes from the fit file. "
            "<i>Weight</i> sets how strictly worse swaps are rejected (10⁸ as in WC_MC_v1)."))
        f = QFormLayout()
        self.mc_cfg = FileField("Configuration (*.rmc6f)")
        self.mc_fit = FileField("Fit file (*.txt)")
        f.addRow("Starting configuration", self.mc_cfg)
        f.addRow("Fit target file", self.mc_fit)
        row = QHBoxLayout()
        self.mc_moves = QSpinBox()
        self.mc_moves.setRange(1000, 2_000_000_000)
        self.mc_moves.setSingleStep(100000)
        self.mc_moves.setValue(500000)
        self.mc_weight = QDoubleSpinBox()
        self.mc_weight.setDecimals(0)
        self.mc_weight.setRange(1, 1e12)
        self.mc_weight.setValue(1e8)
        self.mc_seed = QSpinBox()
        self.mc_seed.setRange(0, 2**31 - 1)
        self.mc_seed.setValue(1)
        self.mc_suffix = QLineEdit("run1")
        for lab, wid in (("Moves", self.mc_moves), ("Weight", self.mc_weight),
                         ("Seed", self.mc_seed), ("Name suffix", self.mc_suffix)):
            row.addWidget(QLabel(lab))
            row.addWidget(wid)
        f.addRow(row)
        lay.addLayout(f)
        b = QHBoxLayout()
        self.mc_run = QPushButton("Run Monte Carlo")
        self.mc_run.clicked.connect(self.run_mc)
        self.mc_bar = QProgressBar()
        b.addWidget(self.mc_run)
        b.addWidget(self.mc_bar, 1)
        lay.addLayout(b)
        self.mc_plot = PlotArea(3.6)
        lay.addWidget(self.mc_plot)
        return w

    def run_mc(self):
        fit = self.mc_fit.text()
        if not fit:
            if self.t_labels is None:
                self.say("Choose a fit file, or make one in tab b.")
                return
            fit = self.save_fit(str(pathlib.Path(self.project.work_dir or ".") / "target_fit.txt"))
        cfgp = self.mc_cfg.text()
        n = self.mc_moves.value()
        self.mc_bar.setRange(0, n)
        self._mc_hist = []

        out = self.out_dir()

        def job(progress=None):
            cfg = read_rmc6f(cfgp)
            res = wc.monte_carlo(cfg, fit, n, weight=self.mc_weight.value(),
                                 seed=self.mc_seed.value(), report_every=max(1000, n // 200),
                                 progress=progress)
            paths = wc.save_mc(res, cfg, self.mc_suffix.text() or "run", owner=self.project.owner,
                               folder=out)
            return res, paths

        def prog(moves, acc, cost):
            self.mc_bar.setValue(moves)
            self._mc_hist.append((moves, cost))
            if len(self._mc_hist) % 10 == 0:
                ax = self.mc_plot.new()
                m, c = zip(*self._mc_hist)
                ax.semilogy(m, np.maximum(c, 1e-16))
                ax.set_xlabel("Moves")
                ax.set_ylabel("Σ (α − target)²")
                self.mc_plot.draw()
        run_in_thread(self, job, busy=[self.mc_run], on_done=self.show_mc, on_progress=prog)

    def show_mc(self, out):
        res, paths = out
        ax1, ax2 = self.mc_plot.new(1, 2)
        mv = [h[0] for h in res.history]
        cost = [max(h[2], 1e-16) for h in res.history]
        ax1.semilogy(mv, cost)
        ax1.set_xlabel("Moves")
        ax1.set_ylabel("Σ (α − target)²")
        ax1.set_title(f"{res.accepted} of {res.moves} swaps accepted")
        S = len(res.target)
        x = np.arange(1, S + 1)
        labels = res.cfg.labels
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if not res.mask[:, i, j].any():
                    continue
                l, = ax2.plot(x, res.alpha_final[:, i, j], "o-", label=f"{labels[i]}{labels[j]} final")
                ax2.plot(x, res.alpha_start[:, i, j], ":", color=l.get_color(), label="start")
                ax2.plot(x, np.where(res.mask[:, i, j], res.target[:, i, j], np.nan), "s",
                         mfc="none", ms=10, color=l.get_color(), label="target")
        ax2.axhline(0, color="0.6", lw=0.8)
        ax2.set_xlabel("Shell")
        ax2.set_ylabel("α")
        ax2.set_xticks(x)
        ax2.legend(fontsize=8)
        self.mc_plot.draw()
        self.mc_plot.reveal()
        self.mc_bar.setValue(self.mc_bar.maximum())
        self.say(f"Done. Wrote {paths['rmc6f'].name} and {paths['log'].name}. "
                 f"Check: running α agrees with a recount to {res.check_max_error:.1e}.")

    # --------------------------------------------------------------- Clapp
    def _clapp_tab(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.addWidget(explain(
            "Each atom's 12 nearest neighbours form one of 144 binary <b>Clapp configurations</b> "
            "(numbered −57…87). The <b>enhancement factor</b> compares how often each appears with a "
            "random alloy of the same composition, in standard deviations: bars beyond the dashed "
            "±3 lines are significant. FCC only. For more than two elements, each way of splitting "
            "them into two groups is shown separately."))
        f = QFormLayout()
        self.c_cfg = FileField("Configuration (*.rmc6f)")
        f.addRow("Configuration", self.c_cfg)
        row = QHBoxLayout()
        self.c_split = QComboBox()
        self.c_which = QComboBox()
        self.c_which.addItems(["Tot", "A", "B", "AB"])
        row.addWidget(QLabel("Split"))
        row.addWidget(self.c_split, 1)
        row.addWidget(QLabel("Centre atom"))
        row.addWidget(self.c_which)
        f.addRow(row)
        lay.addLayout(f)
        b = QHBoxLayout()
        self.c_run = QPushButton("Calculate")
        self.c_run.clicked.connect(self.run_clapp)
        self.c_save = QPushButton("Save .clapp tables")
        self.c_save.setEnabled(False)
        self.c_save.clicked.connect(lambda: self.say(
            "Saved " + ", ".join(p.name for p in clapp.save(self.c_res, self.c_cfgobj,
                                                             self.out_dir()).values())))
        b.addWidget(self.c_run)
        b.addWidget(self.c_save)
        b.addStretch()
        lay.addLayout(b)
        self.c_plot = PlotArea(3.6)
        lay.addWidget(self.c_plot)
        self.c_split.currentIndexChanged.connect(lambda _: self.plot_clapp())
        self.c_which.currentIndexChanged.connect(lambda _: self.plot_clapp())
        self.c_res = None
        return w

    def run_clapp(self):
        p = self.c_cfg.text()

        def job():
            cfg = read_rmc6f(p)
            return cfg, clapp.calculate(cfg)
        run_in_thread(self, job, busy=[self.c_run], on_done=self.show_clapp)

    def show_clapp(self, out):
        self.c_cfgobj, self.c_res = out
        self.c_split.blockSignals(True)
        self.c_split.clear()
        for ga, gb in self.c_res.splits:
            self.c_split.addItem(f"A = {'+'.join(ga)}   vs   B = {'+'.join(gb)}")
        self.c_split.blockSignals(False)
        self.c_save.setEnabled(True)
        self.plot_clapp()
        self.c_plot.reveal()
        msg = f"Clapp configurations found for {self.c_cfgobj.n_atoms - self.c_res.n_skipped} atoms."
        if self.c_res.n_skipped:
            msg += f" {self.c_res.n_skipped} skipped (a neighbour site was empty)."
        self.say(msg)

    def plot_clapp(self):
        if self.c_res is None:
            return
        ax = self.c_plot.new()
        clapp.plot_ef(self.c_res, self.c_split.currentIndex() + 1, self.c_which.currentText(), ax=ax)
        self.c_plot.draw()
