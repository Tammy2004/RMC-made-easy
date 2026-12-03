"""Steps 6–7: build a parameter sweep for the HPC; analyse the results."""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QRadioButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from rmctools import results, sweep
from rmctools.drfile import read_pdf_csv

from .common import ORG, APP, FileField, PlotArea, StepPage, run_in_thread

SUGGESTED = [
    "SWAP_PROBABILITY", "ITERATION_LIMIT",
    "NEUTRON_REAL_SPACE_DATA/RESOLUTION_CORRECTION",
    "NEUTRON_REAL_SPACE_DATA/BROADENING_CORRECTION",
    "NEUTRON_REAL_SPACE_DATA/WEIGHT",
    "filter:resolution", "filter:qbroad", "filter:termination", "filter:lorch",
    "filter:scale", "filter:offset", "filter:noise",
]


def parse_values(text: str) -> list:
    """'0.05, 0.1, 0.2'  or  'start:stop:step' (stop included)."""
    t = text.strip()
    if not t:
        return []
    if ":" in t and "," not in t:
        a, b, s = (float(x) for x in t.split(":"))
        n = int(round((b - a) / s)) + 1
        vals = [round(a + i * s, 10) for i in range(n)]
    else:
        vals = []
        for x in t.replace(";", ",").split(","):
            x = x.strip()
            if x:
                vals.append(float(x))
    return [int(v) if float(v).is_integer() and abs(v) >= 1 else v for v in vals]


def open_folder(path):
    path = str(path)
    if sys.platform.startswith("win"):
        os.startfile(path)  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


class SweepPage(StepPage):
    title = "6. Build an HPC parameter sweep"
    short = "6  Build HPC sweep"
    intro = (
        "Lists every combination of the values you enter, writes a separate checked .dat (and, for "
        "<i>filter:</i> parameters, a separately degraded .dr) for each run <b>here on your computer</b>, "
        "and packs them with a Slurm job-array script into one zip. On Stanage you only unzip and "
        "<code>sbatch run_array.sh</code>; the HPC script copies files and runs RMCProfile, nothing "
        "is edited there, so no run can silently keep an old value.<br>"
        "Values: a list <code>0.05, 0.1, 0.2</code> or a range <code>0:0.035:0.005</code> (start:stop:step). "
        "<b>.dat parameters</b> change how RMCProfile fits; <b>filter:</b> parameters change the target "
        "data. Keep them as separate rows to study each. <i>One at a time</i> varies each "
        "parameter from the first value of the others, needing far fewer runs than <i>every combination</i>.")

    def build(self):
        self.s = QSettings(ORG, APP)
        g = QGroupBox("Parameters")
        lay = QVBoxLayout(g)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Parameter", "Values"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setMinimumHeight(180)
        lay.addWidget(self.table)
        r = QHBoxLayout()
        add = QPushButton("Add parameter")
        add.clicked.connect(lambda: self.add_row())
        rem = QPushButton("Remove selected")
        rem.clicked.connect(lambda: [self.table.removeRow(i.row()) for i in
                                     sorted(self.table.selectionModel().selectedRows(), reverse=True)]
                            or self.update_count())
        self.grid_rb = QRadioButton("Every combination")
        self.oat_rb = QRadioButton("One at a time")
        self.grid_rb.setChecked(True)
        for w in (self.grid_rb, self.oat_rb):
            w.toggled.connect(lambda _: self.update_count())
        self.count = QLabel()
        self.count.setStyleSheet("font-weight:600")
        for w in (add, rem, self.grid_rb, self.oat_rb):
            r.addWidget(w)
        r.addStretch()
        r.addWidget(self.count)
        lay.addLayout(r)
        self.body.addWidget(g)

        g2 = QGroupBox("HPC job (remembered)")
        f = QFormLayout(g2)
        self.hpc = {}
        defaults = sweep.HPCSettings()
        fields = [("job_name", "Job name"), ("wall_time", "Wall time (D-HH:MM:SS)"), ("mem", "Memory"),
                  ("cpus", "CPUs per task"), ("mail_user", "E-mail (optional)"),
                  ("rmc_exe_dir", "RMCProfile exe folder on HPC"),
                  ("container", "Apptainer .sif (optional)"),
                  ("modules", "Modules to load (comma separated)"),
                  ("max_concurrent", "Max runs at once (blank = no limit)")]
        for key, label in fields:
            e = QLineEdit()
            d = getattr(defaults, key)
            d = ", ".join(d) if isinstance(d, list) else ("" if d is None else str(d))
            e.setText(self.s.value(f"hpc/{key}", d))
            self.hpc[key] = e
            f.addRow(label, e)
        self.body.addWidget(g2)

        g3 = QGroupBox("Build")
        f3 = QFormLayout(g3)
        self.outdir = FileField(mode="dir")
        f3.addRow("Output folder", self.outdir)
        self.name = QLineEdit("sweep1")
        f3.addRow("Sweep name", self.name)
        r = QHBoxLayout()
        self.preview_btn = QPushButton("Preview table")
        self.preview_btn.clicked.connect(self.preview)
        self.build_btn = QPushButton("Build bundle")
        self.build_btn.clicked.connect(self.build_bundle)
        self.open_btn = QPushButton("Open folder")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(lambda: open_folder(self._built))
        for w in (self.preview_btn, self.build_btn, self.open_btn):
            r.addWidget(w)
        r.addStretch()
        f3.addRow(r)
        self.body.addWidget(g3)
        self.preview_table = QTableWidget()
        self.preview_table.setMinimumHeight(160)
        self.body.addWidget(self.preview_table)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMinimumHeight(120)
        self.body.addWidget(self.report)

        self.persist = {"out_dir": self.outdir, "name": self.name, "every_combination": self.grid_rb,
                        "one_at_a_time": self.oat_rb}
        self.persist.update({f"hpc_{k}": e for k, e in self.hpc.items()})
        for p, v in (("SWAP_PROBABILITY", "0.05, 0.1"),
                     ("NEUTRON_REAL_SPACE_DATA/RESOLUTION_CORRECTION", "0, 0.02"),
                     ("filter:resolution", "0, 0.02")):
            self.add_row(p, v)

    def get_extra(self):
        rows = []
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 1)
            rows.append([self.table.cellWidget(r, 0).currentText(), it.text() if it else ""])
        return {"parameters": rows}

    def set_extra(self, d):
        if "parameters" in d:
            self.table.setRowCount(0)
            for p, v in d["parameters"]:
                self.add_row(p, v)

    def add_row(self, param="", values=""):
        r = self.table.rowCount()
        self.table.insertRow(r)
        cb = QComboBox()
        cb.setEditable(True)
        cb.addItems(SUGGESTED)
        cb.setCurrentText(param)
        cb.currentTextChanged.connect(lambda _: self.update_count())
        self.table.setCellWidget(r, 0, cb)
        it = QTableWidgetItem(values)
        self.table.setItem(r, 1, it)
        self.table.itemChanged.connect(lambda _: self.update_count())
        self.update_count()

    def params(self) -> dict:
        out = {}
        for r in range(self.table.rowCount()):
            name = self.table.cellWidget(r, 0).currentText().strip()
            it = self.table.item(r, 1)
            if name and it:
                out[name] = parse_values(it.text())
        return out

    def design(self) -> pd.DataFrame:
        p = {k: v for k, v in self.params().items() if v}
        if not p:
            raise ValueError("Add at least one parameter with values.")
        if self.grid_rb.isChecked():
            return sweep.grid(p)
        return sweep.one_at_a_time({k: v[0] for k, v in p.items()}, p)

    def update_count(self):
        try:
            n = len(self.design())
            self.count.setText(f"{n} runs")
            self.count.setStyleSheet("font-weight:600;" + ("color:#b00" if n > 500 else ""))
        except Exception as exc:
            self.count.setText(str(exc).split("\n")[0][:60])

    def refresh(self):
        if not self.outdir.text() and self.project.work_dir:
            self.outdir.setText(self.project.work_dir)

    def hpc_settings(self) -> sweep.HPCSettings:
        h = {k: e.text().strip() for k, e in self.hpc.items()}
        for k, v in h.items():
            self.s.setValue(f"hpc/{k}", v)
        return sweep.HPCSettings(
            job_name=h["job_name"] or "rmc_sweep", wall_time=h["wall_time"], mem=h["mem"],
            cpus=int(h["cpus"] or 1), mail_user=h["mail_user"],
            rmc_exe_dir=h["rmc_exe_dir"], container=h["container"],
            modules=[m.strip() for m in h["modules"].split(",") if m.strip()],
            max_concurrent=int(h["max_concurrent"]) if h["max_concurrent"] else None)

    def preview(self):
        try:
            t = self.design()
        except Exception as exc:
            self.say(str(exc))
            return
        names = [sweep.task_folder_name(pd.Series(r), [c for c in t.columns if c != "id"])
                 for r in t.to_dict("records")]
        t = t.assign(folder=names)
        self.preview_table.setColumnCount(len(t.columns))
        self.preview_table.setHorizontalHeaderLabels(list(t.columns))
        self.preview_table.setRowCount(len(t))
        for i, row in enumerate(t.itertuples(index=False)):
            for j, v in enumerate(row):
                self.preview_table.setItem(i, j, QTableWidgetItem(sweep._fmt(v)))
        self.preview_table.resizeColumnsToContents()

    def build_bundle(self):
        if not self.project.dat:
            self.say("Choose the base .dat in step 1.")
            return
        try:
            table = self.design()
        except Exception as exc:
            self.say(str(exc))
            return
        out = pathlib.Path(self.outdir.text() or self.project.work_dir) / (self.name.text() or "sweep")
        hpc = self.hpc_settings()
        self.preview()
        self.say(f"Building {len(table)} runs in {out} …")
        run_in_thread(self, sweep.build_bundle, self.project.dat, table, out, hpc,
                      cfg_path=self.project.rmc6f or None, target_path=self.project.dr or None,
                      busy=[self.build_btn], on_done=self.built, on_fail=self.failed)

    def built(self, res):
        self._built = res["folder"]
        self.open_btn.setEnabled(True)
        rep = pathlib.Path(res["report"]).read_text()
        notes = sorted({ln for ln in rep.splitlines() if ln.startswith("[")})
        self.report.setPlainText(
            f"Built {res['n_tasks']} runs.\nZip to upload: {res['zip']}\n\nOn the HPC (any folder):\n"
            f"  unzip {pathlib.Path(res['zip']).name} -d {pathlib.Path(res['zip']).stem}\n"
            f"  cd {pathlib.Path(res['zip']).stem}\n  sbatch run_array.sh\n"
            f"Results appear in results/<task folder>; download that folder for step 7, "
            f"with manifest.tsv as the parameter table.\n\nNotes from the checks (once each):\n"
            + "\n".join(notes))
        self.say("Bundle ready.")

    def failed(self, msg):
        self.report.setPlainText(msg)
        self.say("Build stopped: some runs had errors. See the report below (check_report.txt).")


class AnalysisPage(StepPage):
    title = "7. Analyse sweep results"
    short = "7  Analyse results"
    intro = (
        "Point to a downloaded results folder and its parameter table (<code>manifest.tsv</code> from "
        "step 6, or an older <code>Full_config.txt</code>). Runs are matched by task number, so any "
        "parameters work. Each run's final χ² is read from its .chi2 file. Runs with no output are "
        "listed with a status instead of being dropped, and runs with χ² over 5× that of their "
        "neighbours are flagged as <b>outliers</b> (often a run that failed or stalled).<br>"
        "<b>Heatmap</b>: final χ² over two parameters (your 'confusion matrix'), one panel per value "
        "of a third. <b>Trend</b>: final χ² against one parameter, a line per value of another, "
        "mean ± spread over the rest. Select rows in the table for <b>convergence</b> and <b>D(r)</b>.")

    def build(self):
        g = QGroupBox("Load")
        f = QFormLayout(g)
        self.res_dir = FileField(mode="dir")
        self.manifest = FileField("Parameter table (*.tsv *.txt *.csv);;All files (*)")
        f.addRow("Results folder", self.res_dir)
        f.addRow("Parameter table", self.manifest)
        r = QHBoxLayout()
        self.load_btn = QPushButton("Load results")
        self.load_btn.clicked.connect(self.load)
        self.export_btn = QPushButton("Export table (CSV)…")
        self.export_btn.clicked.connect(self.export)
        self.export_btn.setEnabled(False)
        r.addWidget(self.load_btn)
        r.addWidget(self.export_btn)
        r.addStretch()
        f.addRow(r)
        self.body.addWidget(g)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.setMinimumHeight(200)
        self.body.addWidget(self.table)

        g2 = QGroupBox("Plot")
        f2 = QHBoxLayout(g2)
        self.kind = QComboBox()
        self.kind.addItems(["Heatmap", "Trend", "Convergence (selected runs)", "D(r) (selected runs)"])
        self.x = QComboBox()
        self.y = QComboBox()
        self.facet = QComboBox()
        self.logy = QCheckBox("log scale")
        self.logy.setChecked(True)
        self.plot_btn = QPushButton("Plot")
        self.plot_btn.clicked.connect(self.draw_plot)
        for lab, w in (("Type", self.kind), ("x", self.x), ("y / lines", self.y), ("panels", self.facet)):
            w.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            w.setMinimumContentsLength(14)
            f2.addWidget(QLabel(lab))
            f2.addWidget(w, 1)
        f2.addWidget(self.logy)
        f2.addWidget(self.plot_btn)
        f2.addStretch()
        self.body.addWidget(g2)
        self.plot = PlotArea(4.6)
        self.body.addWidget(self.plot)
        self.summary = None
        self.persist = {"results_dir": self.res_dir, "parameter_table": self.manifest,
                        "plot_type": self.kind, "log_scale": self.logy}

    def refresh(self):
        if not self.res_dir.text() and self.project.work_dir:
            self.res_dir.setText(self.project.work_dir)

    def load(self):
        rd, mf = self.res_dir.text(), self.manifest.text()
        if not (rd and mf):
            self.say("Choose both the results folder and the parameter table.")
            return

        def job():
            s = results.collect_sweep(rd, mf)
            params = [c for c in results.read_manifest(mf).columns if c not in ("id", "folder")]
            ok = s["chi2_final"].notna()
            if ok.sum() > 2 and params:
                s.loc[ok, "outlier"] = results.flag_outliers(s[ok], params)["outlier"]
            s["outlier"] = s.get("outlier", False)
            s["outlier"] = s["outlier"].fillna(False).astype(bool)
            return s, params
        run_in_thread(self, job, busy=[self.load_btn], on_done=self.loaded)

    def loaded(self, out):
        self.summary, self.params = out
        s = self.summary
        cols = ["id"] + self.params + ["chi2_final", "moves_gen_final", "status", "outlier"]
        self.table.setSortingEnabled(False)
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(s))
        for i, row in enumerate(s[cols].itertuples(index=False)):
            bad = row[-2] != "ok" or row[-1]
            for j, v in enumerate(row):
                it = QTableWidgetItem()
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                    it.setData(Qt.DisplayRole, float(v) if np.isfinite(v) else float("nan"))
                else:
                    it.setText(str(v))
                if bad:
                    it.setBackground(QColor("#fbe8c0"))
                    it.setForeground(QColor("black"))
                self.table.setItem(i, j, it)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        for cb in (self.x, self.y, self.facet):
            cb.clear()
            cb.addItems((["(none)"] if cb is self.facet else []) + self.params)
        if len(self.params) > 1:
            self.y.setCurrentIndex(1)
        if len(self.params) > 2:
            self.facet.setCurrentIndex(3)
        n_bad = int((s["status"] != "ok").sum())
        self.say(f"Loaded {len(s)} runs: {len(s) - n_bad} with results, {n_bad} without, "
                 f"{int(s['outlier'].sum())} flagged as outliers.")
        self.export_btn.setEnabled(True)

    def export(self):
        from PySide6.QtWidgets import QFileDialog
        p, _ = QFileDialog.getSaveFileName(self, "Export", str(pathlib.Path(self.res_dir.text()) /
                                                              "sweep_summary.csv"), "CSV (*.csv)")
        if p:
            self.summary.drop(columns=["folder", "chi2_path", "pdf_path", "log_path"],
                              errors="ignore").to_csv(p, index=False)
            self.say(f"Exported {p}")

    def selected_rows(self):
        ids = sorted({int(self.table.item(i.row(), 0).data(Qt.DisplayRole))
                      for i in self.table.selectionModel().selectedRows()})
        return self.summary[self.summary["id"].isin(ids)]

    def draw_plot(self):
        if self.summary is None:
            return
        k = self.kind.currentIndex()
        try:
            [self.heatmap, self.trend, self.convergence, self.pdfs][k]()
        except Exception as exc:
            self.say(f"Could not plot: {exc}")
            return
        self.plot.draw()
        self.plot.reveal()

    def _ok(self):
        return self.summary[(self.summary["status"] == "ok") & ~self.summary["outlier"]]

    def heatmap(self):
        x, y, fc = self.x.currentText(), self.y.currentText(), self.facet.currentText()
        s = self._ok()
        facets = [None] if fc == "(none)" else sorted(s[fc].unique())
        n = len(facets)
        ncol = min(4, n)
        nrow = int(np.ceil(n / ncol))
        axes = np.atleast_1d(self.plot.new(nrow, ncol, squeeze=False)).ravel()
        vals = s["chi2_final"].to_numpy(float)
        if self.logy.isChecked():
            vals = np.log10(vals)
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        im = None
        for ax, fv in zip(axes, facets):
            sub = s if fv is None else s[s[fc] == fv]
            piv = sub.groupby([y, x])["chi2_final"].mean().unstack(x)
            z = np.log10(piv.values) if self.logy.isChecked() else piv.values
            im = ax.imshow(z, origin="lower", aspect="auto", cmap="viridis_r", vmin=vmin, vmax=vmax)
            ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns], fontsize=7)
            ax.set_yticks(range(len(piv.index)), [f"{c:g}" for c in piv.index], fontsize=7)
            for (i, j), v in np.ndenumerate(piv.values):
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2g}", ha="center", va="center", fontsize=6,
                            color="white" if (z[i, j] - vmin) > 0.5 * (vmax - vmin) else "black")
            ax.set_xlabel(x, fontsize=8)
            ax.set_ylabel(y, fontsize=8)
            if fv is not None:
                ax.set_title(f"{fc} = {fv:g}", fontsize=9)
        for ax in axes[n:]:
            ax.set_visible(False)
        cb = self.plot.fig.colorbar(im, ax=axes[:n].tolist(), shrink=0.9)
        cb.set_label("log₁₀ final χ²" if self.logy.isChecked() else "final χ²")

    def trend(self):
        x, g = self.x.currentText(), self.y.currentText()
        s = self._ok()
        ax = self.plot.new()
        for gv, sub in s.groupby(g):
            a = sub.groupby(x)["chi2_final"].agg(["mean", "std"]).reset_index()
            l, = ax.plot(a[x], a["mean"], "o-", label=f"{g} = {gv:g}")
            ax.fill_between(a[x], a["mean"] - a["std"].fillna(0), a["mean"] + a["std"].fillna(0),
                            color=l.get_color(), alpha=0.15)
        if self.logy.isChecked():
            ax.set_yscale("log")
        ax.set_xlabel(x)
        ax.set_ylabel("final χ² (mean ± std over other parameters)")
        ax.legend(fontsize=8)

    def convergence(self):
        rows = self.selected_rows()
        if rows.empty:
            raise ValueError("select one or more runs in the table first")
        ax = self.plot.new()
        for _, r in rows.iterrows():
            if r["chi2_path"] is None:
                continue
            c = results.read_chi2(r["chi2_path"])
            lab = ", ".join(f"{p.split('/')[-1]}={r[p]:g}" for p in self.params)
            ax.plot(c["moves_gen"], c["chi2_expt1"], lw=1, label=f"#{int(r['id'])} {lab}")
        if self.logy.isChecked():
            ax.set_yscale("log")
        ax.set_xlabel("Moves generated")
        ax.set_ylabel("χ² (Expt_1)")
        ax.legend(fontsize=7)

    def pdfs(self):
        rows = self.selected_rows()
        if rows.empty:
            raise ValueError("select one or more runs in the table first")
        ax = self.plot.new()
        shown = False
        for _, r in rows.iterrows():
            if r["pdf_path"] is None:
                continue
            d = read_pdf_csv(r["pdf_path"])
            if not shown:
                ax.plot(d["r"], d["expt"], "k", lw=1.4, label="target (Expt)")
                shown = True
            ax.plot(d["r"], d["calc"], lw=0.9, label=f"#{int(r['id'])} calc")
        ax.set_xlim(0, 12)
        ax.set_xlabel("r (Å)")
        ax.set_ylabel("D(r)")
        ax.legend(fontsize=7)
