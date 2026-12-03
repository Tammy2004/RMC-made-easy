"""Drive every GUI page offscreen with real files and save screenshots."""
import os, sys, time, shutil, pathlib
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
os.environ["PATH"] = "/tmp/fakebin:" + os.environ["PATH"]
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
app = QApplication(sys.argv)
from rmcgui.app import MainWindow, STYLE
from rmcgui.common import ORG, APP
QSettings(ORG, APP).clear()
app.setStyle("Fusion"); app.setStyleSheet(STYLE)
w = MainWindow(); w.resize(1250, 900); w.show()
P = {type(p).__name__: p for p in w.pages}
OUT = pathlib.Path("/tmp/shots"); OUT.mkdir(exist_ok=True)

def wait(btn, timeout=300):
    t = time.time()
    app.processEvents()
    while not btn.isEnabled():
        app.processEvents(); time.sleep(0.05)
        if time.time() - t > timeout: raise TimeoutError(btn.text())
    for _ in range(20): app.processEvents(); time.sleep(0.02)

def shot(i, name, page=None, scroll_to=None):
    w.steps.setCurrentRow(i); app.processEvents()
    if page is not None and scroll_to is not None:
        sa = page.findChild(__import__("PySide6.QtWidgets",fromlist=["QScrollArea"]).QScrollArea)
        sa.verticalScrollBar().setValue(scroll_to); app.processEvents()
    w.grab().save(str(OUT / f"{name}.png"))

work = pathlib.Path("/tmp/gui_work"); shutil.rmtree(work, ignore_errors=True); work.mkdir()
for f in ["Ni66Cr33_Random2.dat", "Ni66Cr33_Random2.rmc6f", "Ni66Cr33_Random2.dr"]:
    shutil.copy(f"/tmp/run/{f}", work / f)
shutil.copy("/mnt/user-data/uploads/0dd6f4a2-Ni66Cr33_Random2.dat", work / "Ni66Cr33_Random2.dat")

# 1 setup
s = P["SetupPage"]; w.steps.setCurrentRow(0)
s.dat.setText(work / "Ni66Cr33_Random2.dat"); s.dat_chosen(str(work / "Ni66Cr33_Random2.dat"))
s.setup.setText("/tmp/fake_setup.sh"); w.project.set(setup="/tmp/fake_setup.sh")
s.test_programs(); wait(s.test_btn); shot(0, "1_setup")
print("setup:", w.project.dat, w.project.rmc6f, w.project.dr, "|", s.prog.text()[:80])

# 2 checks
c = P["CheckPage"]; w.steps.setCurrentRow(1); c.run_checks(); wait(c.run_btn); shot(1, "2_check")
print("check rows:", c.issues.rowCount(), "| dat table rows:", c.table.rowCount())

# 3 SRO
r = P["SROPage"]; w.steps.setCurrentRow(2); r.m_shells.setValue(4); r.measure(); wait(r.m_run)
shot(2, "3a_measure"); r.to_target()
r.t_table.item(0, 0).setText("-0.12"); r.t_table.item(1, 0).setText("0.06")
shot(2, "3b_target")
r.tabs.setCurrentIndex(2); r.mc_moves.setValue(60000); r.run_mc(); wait(r.mc_run); shot(2, "3c_mc")
print("mc:", r.logbox.toPlainText().splitlines()[-1][:120])
r.tabs.setCurrentIndex(3); r.c_cfg.setText(str(work / "Ni66Cr33_Random2_postMC_run1.rmc6f")); r.run_clapp(); wait(r.c_run); shot(2, "3d_clapp")

# 4 gaussdist (stand-in)
d = P["DisplacePage"]; w.steps.setCurrentRow(3); d.run(); wait(d.run_btn); shot(3, "4_gaussdist")
print("gauss:", d.logbox.toPlainText().splitlines()[-1][:140])

# 5 target
t = P["TargetPage"]; w.steps.setCurrentRow(4); t.calculate(); wait(t.calc_btn)
t.fw["qbroad"][0].setChecked(True); t.fw["qbroad"][1].setValue(0.01)
t.fw["termination"][0].setChecked(True); t.fw["noise"][0].setChecked(True); t.fw["noise"][1].setValue(0.3)
t.save(); shot(4, "5_target"); shot(4, "5_target_lower", t, 600)
print("target:", t.src_label.text(), "|", t.logbox.toPlainText().splitlines()[-1][:100])

# 6 sweep
sw = P["SweepPage"]; w.steps.setCurrentRow(5)
d0 = __import__("rmctools.datfile", fromlist=["DatFile"]).DatFile.read(work / "Ni66Cr33_Random2.dat")
d0.set("END_POINT", 3520); d0.write(work / "Ni66Cr33_Random2.dat")
sw.preview(); sw.build_bundle(); wait(sw.build_btn); shot(5, "6_sweep"); shot(5, "6_sweep_lower", sw, 700)
print("sweep:", sw.report.toPlainText().splitlines()[0])

# 7 analysis: fake results for the 8 runs built above
b = work / "sweep1"; man = pd.read_csv(b / "manifest.tsv", sep="\t")
chi = pd.read_csv("/mnt/user-data/uploads/b180c155-Ni66Cr33_Random2.chi2", sep=r"\s+")
for _, row in man.iterrows():
    fdir = b / "results" / row["folder"]; fdir.mkdir(parents=True)
    k = (1 + 40 * abs(row["NEUTRON_REAL_SPACE_DATA/RESOLUTION_CORRECTION"] - row["filter:resolution"])) * (1 + row["SWAP_PROBABILITY"])
    if row["id"] == 5: continue                      # a run with no output
    c2 = chi.copy(); c2["Expt_1"] = c2["Expt_1"] * k * (30 if row["id"] == 3 else 1)
    c2.to_csv(fdir / "Ni66Cr33_Random2.chi2", sep=" ", index=False)
    shutil.copy("/mnt/user-data/uploads/e1b8463d-Ni66Cr33_Random2_PDF1.csv", fdir / "Ni66Cr33_Random2_PDF1.csv")
a = P["AnalysisPage"]; w.steps.setCurrentRow(6)
a.res_dir.setText(b / "results"); a.manifest.setText(b / "manifest.tsv"); a.load(); wait(a.load_btn)
a.x.setCurrentText("NEUTRON_REAL_SPACE_DATA/RESOLUTION_CORRECTION"); a.y.setCurrentText("filter:resolution")
a.facet.setCurrentText("SWAP_PROBABILITY"); a.kind.setCurrentIndex(0); a.draw_plot(); shot(6, "7a_heatmap")
a.kind.setCurrentIndex(1); a.draw_plot(); shot(6, "7b_trend", a, 400)
a.table.selectRow(0); a.table.selectRow(1)
from PySide6.QtCore import QItemSelectionModel
sm = a.table.selectionModel(); sm.select(a.table.model().index(1, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
a.kind.setCurrentIndex(2); a.draw_plot(); shot(6, "7c_conv", a, 400)
print("analysis:", a.logbox.toPlainText().splitlines())
