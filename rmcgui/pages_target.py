"""Steps 4–5: thermal displacement with gaussdist; synthetic target data with
forward calculation and degradation filters."""
from __future__ import annotations

import pathlib
import re

import numpy as np
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from rmctools import filters as F
from rmctools import forward, gaussdist
from rmctools.drfile import provenance, read_dr, read_pdf_csv, write_dr
from rmctools.rmc6f import read_rmc6f

from .common import FileField, PlotArea, StepPage, run_in_thread


class DisplacePage(StepPage):
    title = "4. Thermal displacement (gaussdist)"
    short = "4  Thermal displacement"
    intro = (
        "A perfect lattice gives a PDF of infinitely sharp peaks, which a real sample never has and "
        "which no model with moving atoms can match. RMCProfile's <b>gaussdist</b> shifts every atom "
        "by a small random amount (variance <b>U</b>, in Å²) so peaks get a realistic width. With "
        "<b>correlated motion</b>, bonded neighbours move partly together, so the nearest-neighbour "
        "peak is narrower than the rest, as in real materials.<br>"
        "<b>U</b>: Ni at room temperature is about 0.005 Å² (σ ≈ 0.07 Å). gaussdist's own example, "
        "0.08, is very large.<br><b>Bonding cutoff</b>: pairs closer than this count as bonded; it must be "
        "<i>longer</i> than the nearest-neighbour distance or nothing is bonded. The suggestion is "
        "halfway between the 1st and 2nd neighbour shells.<br>"
        "Element types don't change, so Warren–Cowley and Clapp results are unaffected, as long as "
        "atoms stay close enough to their sites (checked after the run).")

    def build(self):
        g = QGroupBox("Settings")
        f = QFormLayout(g)
        self.cfg = FileField("Configuration (*.rmc6f)")
        f.addRow("Configuration", self.cfg)
        self.u = QDoubleSpinBox()
        self.u.setDecimals(4)
        self.u.setRange(0.0001, 1.0)
        self.u.setSingleStep(0.001)
        self.u.setValue(0.006)
        self.sigma = QLabel()
        r = QHBoxLayout()
        r.addWidget(self.u)
        r.addWidget(self.sigma)
        r.addStretch()
        f.addRow("Variance U (Å²)", r)
        self.corr = QCheckBox("Correlated motion of bonded atoms")
        self.corr.setChecked(True)
        f.addRow(self.corr)
        self.cut = QTableWidget(0, 2)
        self.cut.setHorizontalHeaderLabels(["Pair", "Bonding cutoff (Å), 0 = not bonded"])
        self.cut.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cut.verticalHeader().hide()
        self.cut.setMinimumHeight(60)
        f.addRow(self.cut)
        self.narrow = QDoubleSpinBox()
        self.narrow.setRange(0, 1)
        self.narrow.setSingleStep(0.05)
        self.narrow.setValue(0.45)
        f.addRow("Gaussian narrowing", self.narrow)
        self.out = FileField("Configuration (*.rmc6f)", mode="save")
        f.addRow("Save as", self.out)
        self.body.addWidget(g)
        b = QHBoxLayout()
        self.run_btn = QPushButton("Run gaussdist")
        self.run_btn.clicked.connect(self.run)
        b.addWidget(self.run_btn)
        b.addStretch()
        self.body.addLayout(b)
        self.plot = PlotArea(3.6)
        self.body.addWidget(self.plot)
        self.u.valueChanged.connect(self.update_sigma)
        self.u.valueChanged.connect(lambda _: self.default_out())
        self.cfg.changed.connect(lambda _: (self.fill_cutoffs(), self.default_out()))
        self.corr.toggled.connect(lambda on: (self.cut.setEnabled(on), self.narrow.setEnabled(on)))
        self.update_sigma()
        self.persist = {"cfg": self.cfg, "u": self.u, "correlated": self.corr,
                        "narrowing": self.narrow, "out": self.out}

    def get_extra(self):
        return {"cutoffs": [self.cut.item(r, 1).text() for r in range(self.cut.rowCount())]}

    def set_extra(self, d):
        out = self.out.text()            # filling cutoffs resets the default name; keep yours
        self.fill_cutoffs()
        self.out.setText(out)
        vals = d.get("cutoffs") or []
        if len(vals) == self.cut.rowCount():
            for r, v in enumerate(vals):
                self.cut.item(r, 1).setText(v)

    def update_sigma(self):
        self.sigma.setText(f"σ = {np.sqrt(self.u.value()):.3f} Å per axis")

    def refresh(self):
        if not self.cfg.text() and self.project.rmc6f:
            self.cfg.setText(self.project.rmc6f)
            self.fill_cutoffs()
            self.default_out()

    def default_out(self):
        p = pathlib.Path(self.cfg.text() or "")
        cur = self.out.text()
        # only replace an empty or automatically made name (…_U<number>.rmc6f)
        if p.name and (not cur or re.search(r"_U[\d.eE-]+\.rmc6f$", cur)):
            folder = pathlib.Path(self.project.work_dir) if self.project.work_dir else p.parent
            self.out.setText(folder / f"{p.stem}_U{self.u.value():g}.rmc6f")

    def fill_cutoffs(self):
        try:
            cfg = read_rmc6f(self.cfg.text())
        except Exception:
            return
        cut = gaussdist.suggest_cutoff(cfg)
        L = cfg.labels
        pairs = [(i, j) for i in range(len(L)) for j in range(i, len(L))]
        self.cut.setRowCount(len(pairs))
        for r, (i, j) in enumerate(pairs):
            it = QTableWidgetItem(f"{L[i]}–{L[j]}")
            self.cut.setItem(r, 0, it)
            self.cut.setItem(r, 1, QTableWidgetItem(f"{cut:g}"))
        h = self.cut.horizontalHeader().height() + sum(self.cut.rowHeight(r) for r in range(len(pairs)))
        self.cut.setFixedHeight(h + 2 * self.cut.frameWidth() + 2)
        nn = cfg.lattice_parameter[0] / np.sqrt(2)
        self.say(f"Nearest-neighbour distance {nn:.3f} Å, 2nd shell {cfg.lattice_parameter[0]:.3f} Å; "
                 f"suggested cutoff {cut:g} Å.")

    def run(self):
        cuts = [float(self.cut.item(r, 1).text()) for r in range(self.cut.rowCount())]
        src, dst = self.cfg.text(), self.out.text()
        env = self.project.env()
        u, corr, nar = self.u.value(), self.corr.isChecked(), self.narrow.value()

        def job():
            res = gaussdist.run(src, dst, u, correlated=corr, cutoffs=cuts, narrowing=nar, env=env)
            before, after = read_rmc6f(src), read_rmc6f(dst)
            d = after.frac - before.frac
            d -= np.rint(d)
            d *= np.asarray(before.cell[:3])
            return res, d, after
        self.say("Running gaussdist (a few minutes for a large box)…")
        run_in_thread(self, job, busy=[self.run_btn], on_done=self.show)

    def show(self, out):
        res, d, after = out
        ax1, ax2 = self.plot.new(1, 2)
        sig = np.sqrt(self.u.value())
        x = np.linspace(-4 * sig, 4 * sig, 200)
        ax1.hist(d.ravel(), bins=80, density=True, alpha=0.7, label="atom shifts")
        ax1.plot(x, np.exp(-x ** 2 / (2 * sig ** 2)) / (sig * np.sqrt(2 * np.pi)), "k--",
                 label=f"Gaussian, U = {self.u.value():g}")
        ax1.set_xlabel("Shift along x, y, z (Å)")
        ax1.legend(fontsize=8)
        off = after.grid_offsets()
        ax2.hist(off, bins=60)
        ax2.axvline(0.5, color="r", ls="--")
        ax2.set_xlabel("Distance from lattice site (half-cells)")
        ax2.set_title("must stay well below 0.5 (red)", fontsize=9)
        self.plot.draw()
        self.plot.reveal()
        self.say(f"Wrote {pathlib.Path(res.output).name}. gaussdist seeds {res.seeds}. "
                 f"Measured σ = {d.std():.3f} Å (expected {sig:.3f}). Furthest from a site: "
                 f"{res.max_offset_halfcells:.2f} half-cells.")
        self.project.log.emit(f"gaussdist answers used:\n{res.answers}")


FILTER_INFO = [
    # key, label, default, step, decimals, rmc keyword?, help
    ("qbroad", "Q-broadening, Qbroad", 0.01, 0.005, 4, True,
     "Gaussian peak broadening growing with r, σ = Qbroad·r. Keeps peak area. (BROADENING_CORRECTION)"),
    ("resolution", "Resolution damping, x", 0.01, 0.005, 4, True,
     "Multiplies the curve by exp(−r·x): peaks fade with r. (RESOLUTION_CORRECTION)"),
    ("qdamp_pdfgui", "Qdamp (PDFgui form)", 0.03, 0.005, 4, False,
     "exp(−(r·Qdamp)²/2), the PDFgui convention, for comparison."),
    ("termination", "Termination, Qmax (Å⁻¹)", 25.0, 1.0, 1, True,
     "Finite Q range: sinc ripples around every peak. (CONVOLVE :: Qmax)"),
    ("lorch", "Lorch, Qmax (Å⁻¹)", 25.0, 1.0, 1, False,
     "Lorch-modified transform: broader peaks, damped ripples."),
    ("scale", "Scale factor", 0.95, 0.01, 3, False,
     "Multiplies everything: a normalisation error (density, composition, corrections). "
     "Changes peak areas. RMCProfile can fit it out with FITTED_SCALE."),
    ("offset", "Offset", 0.5, 0.1, 3, False,
     "Adds a constant: background-subtraction error. RMCProfile can fit it with FITTED_OFFSET."),
    ("noise", "Noise, σ", 0.2, 0.05, 3, False,
     "Random Gaussian noise (seeded, so repeatable)."),
]


class TargetPage(StepPage):
    title = "5. Synthetic target data"
    short = "5  Synthetic target"
    intro = (
        "Makes the D(r) that RMCProfile will be asked to fit. <b>First</b> calculate the D(r) of a "
        "configuration (the 'truth'); <b>then</b> degrade it with filters that imitate real data "
        "problems; <b>then</b> save it as a .dr with a header that records exactly what was done.<br>"
        "The calculation runs RMCProfile on your computer with a NEUTRON_REAL_SPACE_DUMMY_DATA "
        "block (about 2 minutes for 32 000 atoms) up to half the box. You can instead load an "
        "existing *_PDF1.csv or .dr.<br>"
        "<b>RMC</b> marks filters that RMCProfile can <i>also</i> apply to its own calculated curve while "
        "fitting (same formula, set in the .dat). The two are independent: what you set <b>here</b> is "
        "built into the target data (the 'truth' the experiment gave), what you set in the <b>.dat</b> "
        "is what RMCProfile assumes. Example: make the target with resolution 0.03, then fit it with "
        "RESOLUTION_CORRECTION 0, 0.01, 0.03 and 0.05 (step 6) to see how wrong that assumption can "
        "be before the structure suffers. Filters run in the order listed.")

    def build(self):
        g = QGroupBox("a. The undegraded D(r)")
        f = QFormLayout(g)
        self.src_cfg = FileField("Configuration (*.rmc6f)")
        f.addRow("Configuration", self.src_cfg)
        r = QHBoxLayout()
        self.calc_btn = QPushButton("Calculate with RMCProfile")
        self.calc_btn.clicked.connect(self.calculate)
        self.load_btn = QPushButton("…or load *_PDF1.csv / .dr")
        self.load_btn.clicked.connect(self.load_existing)
        r.addWidget(self.calc_btn)
        r.addWidget(self.load_btn)
        r.addStretch()
        f.addRow(r)
        self.src_label = QLabel("No curve loaded yet.")
        f.addRow(self.src_label)
        self.body.addWidget(g)

        g2 = QGroupBox("b. Degradation filters")
        grid = QGridLayout(g2)
        self.fw = {}
        for row, (key, label, val, step, dec, rmc, tip) in enumerate(FILTER_INFO):
            cb = QCheckBox(label)
            sp = QDoubleSpinBox()
            sp.setDecimals(dec)
            sp.setRange(-1e6, 1e6)
            sp.setSingleStep(step)
            sp.setValue(val)
            sp.setEnabled(False)
            cb.toggled.connect(sp.setEnabled)
            cb.toggled.connect(lambda _: self.preview())
            sp.valueChanged.connect(lambda _: self.preview())
            tag = QLabel("RMC" if rmc else "")
            tag.setStyleSheet("color:#2a6;font-weight:600")
            help_ = QLabel(tip)
            help_.setWordWrap(True)
            help_.setStyleSheet("color:palette(mid)")
            for c, wdg in enumerate((cb, sp, tag, help_)):
                grid.addWidget(wdg, row, c)
            for w in (cb, sp):
                w.setToolTip(tip)
            self.fw[key] = (cb, sp)
        grid.setColumnStretch(3, 1)
        r = QHBoxLayout()
        r.addWidget(QLabel("Noise seed"))
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.valueChanged.connect(lambda _: self.preview())
        r.addWidget(self.seed)
        r.addSpacing(20)
        r.addWidget(QLabel("Show r from"))
        self.rlo = QDoubleSpinBox()
        self.rhi = QDoubleSpinBox()
        for s, v in ((self.rlo, 0.0), (self.rhi, 12.0)):
            s.setRange(0, 1000)
            s.setValue(v)
            s.valueChanged.connect(lambda _: self.preview())
        r.addWidget(self.rlo)
        r.addWidget(QLabel("to"))
        r.addWidget(self.rhi)
        r.addWidget(QLabel("Å"))
        r.addStretch()
        grid.addLayout(r, len(FILTER_INFO), 0, 1, 4)
        self.body.addWidget(g2)

        self.plot = PlotArea(3.6)
        self.body.addWidget(self.plot)

        g3 = QGroupBox("c. Save")
        f3 = QFormLayout(g3)
        self.out = FileField("Data (*.dr)", mode="save")
        f3.addRow("Save .dr as", self.out)
        b = QHBoxLayout()
        self.save_btn = QPushButton("Save .dr")
        self.save_btn.clicked.connect(self.save)
        b.addWidget(self.save_btn)
        b.addStretch()
        f3.addRow(b)
        self.body.addWidget(g3)
        self.r = self.y = None
        self.persist = {"cfg": self.src_cfg, "seed": self.seed, "r_from": self.rlo,
                        "r_to": self.rhi, "out": self.out}
        for k, (cb, sp) in self.fw.items():
            self.persist[f"use_{k}"] = cb
            self.persist[f"value_{k}"] = sp
        self._loaded_from = ""

    def get_extra(self):
        return {"curve_file": self._loaded_from}

    def set_extra(self, d):
        # reload the undegraded curve if it came from a file that still exists
        p = d.get("curve_file")
        if p and pathlib.Path(p).exists():
            self.load_path(pathlib.Path(p))

    def refresh(self):
        if not self.src_cfg.text() and self.project.rmc6f:
            self.src_cfg.setText(self.project.rmc6f)

    def settings(self):
        return {k: sp.value() for k, (cb, sp) in self.fw.items() if cb.isChecked()}

    def calculate(self):
        cfgp, dat = self.src_cfg.text(), self.project.dat
        if not dat:
            self.say("Choose a .dat in step 1: its moves/atoms settings are reused.")
            return
        env = self.project.env()
        self.say("Running RMCProfile forward calculation…")
        def done(df):
            keep = pathlib.Path(self.project.work_dir or pathlib.Path(cfgp).parent) / \
                f"{pathlib.Path(cfgp).stem}_PDF1_Dummy.csv"
            df.rename(columns={"r": "r (Ang)", "calc": "PDF (RMC_Dummy)"}).to_csv(keep, index=False)
            self._loaded_from = str(keep)
            self.set_curve(df["r"].to_numpy(), df["calc"].to_numpy(),
                           f"calculated from {pathlib.Path(cfgp).name} (kept as {keep.name})",
                           pathlib.Path(cfgp).name)
        run_in_thread(self, forward.calculate, cfgp, dat, env=env, busy=[self.calc_btn],
                      on_done=done)

    def load_existing(self):
        from PySide6.QtWidgets import QFileDialog
        p, _ = QFileDialog.getOpenFileName(self, "PDF", self.project.work_dir,
                                           "PDF (*.csv *.dr *.gr);;All files (*)")
        if not p:
            return
        self.load_path(pathlib.Path(p))

    def load_path(self, p: pathlib.Path):
        self._loaded_from = str(p)
        if p.suffix.lower() == ".csv":
            df = forward.read_dummy_csv(p) if "dummy" in p.name.lower() else read_pdf_csv(p)
            r, y = df["r"].to_numpy(), df["calc"].to_numpy()
        else:
            r, y, _, _ = read_dr(p)
        self.set_curve(r, y, f"loaded from {p.name}", p.name)

    def set_curve(self, r, y, how, source_name):
        self.r, self.y, self.source = np.asarray(r), np.asarray(y), source_name
        try:
            half = read_rmc6f(self.src_cfg.text()).half_box
            if r[-1] > half + 1e-6:
                m = r <= half + 1e-9
                self.r, self.y = self.r[m], self.y[m]
                how += f", trimmed to half the box ({half:g} Å)"
        except Exception:
            pass
        self.src_label.setText(f"{len(self.r)} points, r = {self.r[0]:g}–{self.r[-1]:g} Å, {how}.")
        self._reveal_next = True
        base = pathlib.Path(self.project.work_dir or ".")
        self.out.setText(base / f"{pathlib.Path(source_name).stem}_target.dr")
        self.preview()

    def degraded(self):
        return F.apply(self.r, self.y, self.settings(), seed=self.seed.value())

    def preview(self):
        if self.r is None:
            return
        try:
            yy = self.degraded()
        except Exception as exc:
            self.say(f"Filter error: {exc}")
            return
        ax = self.plot.new()
        m = (self.r >= self.rlo.value()) & (self.r <= self.rhi.value())
        ax.plot(self.r[m], self.y[m], color="0.65", lw=0.8, label="undegraded")
        ax.plot(self.r[m], yy[m], lw=1.1, label="degraded" if self.settings() else "(no filters)")
        lo, hi = np.percentile(np.r_[yy[m], self.y[m]], [1, 99.8])
        pad = 0.1 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("D(r)")
        ax.legend(fontsize=8)
        s = self.settings()
        ax.set_title(", ".join(f"{k} = {v:g}" for k, v in s.items()) or "no filters", fontsize=9)
        self.plot.draw()
        if getattr(self, "_reveal_next", False) and self.isVisible():
            self._reveal_next = False
            self.plot.reveal()

    def save(self):
        if self.r is None:
            self.say("Calculate or load a curve first.")
            return
        s = self.settings()
        if "noise" in s:
            s["noise_seed"] = self.seed.value()
        p = write_dr(self.out.text(), self.r, self.degraded(), provenance(self.source, s))
        self.say(f"Saved {p.name} ({len(self.r)} points). Use it as the data file in step 1 or the "
                 "sweep, and set END_POINT to at most this many points.")
