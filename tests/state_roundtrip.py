"""Remembering fields, project files, moved folders, recent list, unsaved-changes flag."""
import os, sys, json, shutil, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
os.environ["PATH"] = "/tmp/fakebin:" + os.environ["PATH"]
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox
app = QApplication(sys.argv)
from rmcgui import app as A
from rmcgui.common import ORG, APP
QMessageBox.information = staticmethod(lambda *a, **k: print("  [info box]", a[2][:90].replace("\n", " | ")))
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Discard)
QSettings(ORG, APP).clear()

work = pathlib.Path("/tmp/state_work"); shutil.rmtree(work, ignore_errors=True); work.mkdir()
for f in ["Ni66Cr33_Random2.dat", "Ni66Cr33_Random2.rmc6f", "Ni66Cr33_Random2.dr"]:
    shutil.copy(f"/tmp/run/{f}", work / f)
shutil.copy("/tmp/orig/target_fit.txt", work / "target_fit.txt")

def page(w, name): return next(p for p in w.pages if type(p).__name__ == name)

# ---- session 1: fill things in, then close
w = A.MainWindow()
s = page(w, "SetupPage"); s.dat_chosen(str(work / "Ni66Cr33_Random2.dat"))
w.project.set(setup="/tmp/fake_setup.sh", owner="Tamanna")
sro = page(w, "SROPage"); sro.refresh()
sro.mc_moves.setValue(123456); sro.mc_fit.setText(work / "target_fit.txt"); sro.mc_suffix.setText("ordered")
sro.m_shells.setValue(4); sro.load_target(["Ni", "Cr"], __import__("numpy").zeros((4, 2, 2)))
sro.t_table.item(0, 0).setText("-0.11"); sro.t_table.item(2, 0).setText("")
d = page(w, "DisplacePage"); d.refresh(); d.u.setValue(0.007); d.cut.item(1, 1).setText("2.9")
t = page(w, "TargetPage"); t.fw["lorch"][0].setChecked(True); t.fw["lorch"][1].setValue(22.5)
t.load_path(pathlib.Path("/mnt/user-data/uploads/e1b8463d-Ni66Cr33_Random2_PDF1.csv"))
sw = page(w, "SweepPage"); sw.set_extra({"parameters": [["ITERATION_LIMIT", "1e5, 1e6"], ["filter:lorch", "20:30:5"]]})
sw.oat_rb.setChecked(True); sw.hpc["mem"].setText("32G")
w.steps.setCurrentRow(4)
w.close(); del w

# ---- session 2: everything should be back
w = A.MainWindow()
sro, d, t, sw = (page(w, n) for n in ("SROPage", "DisplacePage", "TargetPage", "SweepPage"))
checks = {
    "project .dat": w.project.dat.endswith("Ni66Cr33_Random2.dat"),
    "setup + owner": (w.project.setup, w.project.owner) == ("/tmp/fake_setup.sh", "Tamanna"),
    "MC moves/suffix/fit": (sro.mc_moves.value(), sro.mc_suffix.text(), sro.mc_fit.text().endswith("target_fit.txt")) == (123456, "ordered", True),
    "target table (incl. blank cell)": [sro.t_table.item(i, 0).text() for i in range(4)] == ["-0.11", "0.000000", "", "0.000000"],
    "gaussdist U + cutoff": (round(d.u.value(), 4), d.cut.item(1, 1).text(), d.out.text().endswith("_U0.007.rmc6f")) == (0.007, "2.9", True),
    "filters": (t.fw["lorch"][0].isChecked(), t.fw["lorch"][1].value()) == (True, 22.5),
    "target curve reloaded": t.r is not None and len(t.r) == 3520,
    "sweep table + mode": (sw.get_extra()["parameters"], sw.oat_rb.isChecked()) == ([["ITERATION_LIMIT", "1e5, 1e6"], ["filter:lorch", "20:30:5"]], True),
    "sweep run count": sw.count.text() == "4 runs",
    "HPC memory": sw.hpc["mem"].text() == "32G",
    "last step": w.steps.currentRow() == 4,
}
for k, v in checks.items(): print(f"  {'OK ' if v else 'BAD'} restart: {k}")

# ---- project file
assert w._write(work / "study.rmcproj")
body = json.loads((work / "study.rmcproj").read_text())
print("  project file paths:", body["project"]["dat"], "|", body["pages"]["SROPage"]["mc_fit"])
print("  dirty after save:", w.dirty(), "| title:", w.windowTitle())
sro.mc_moves.setValue(7777); w.update_title()
print("  dirty after edit:", w.dirty(), "| title:", w.windowTitle())
w._write(work / "study.rmcproj")

# ---- move the whole folder, open from the new place
moved = pathlib.Path("/tmp/state_moved"); shutil.rmtree(moved, ignore_errors=True); shutil.copytree(work, moved)
shutil.rmtree(work)
w.new_project()
print("  after New: dat =", repr(w.project.dat), "| mc_fit =", repr(sro.mc_fit.text()), "| moves kept =", sro.mc_moves.value())
assert w.open_project(moved / "study.rmcproj", ask=False)
print("  reopened from moved folder: dat =", w.project.dat)
print("  fit file =", sro.mc_fit.text(), "| moves =", sro.mc_moves.value(), "| missing =", w.missing_files())
print("  dirty after open:", w.dirty())
print("  recent:", [pathlib.Path(p).parent.name + "/" + pathlib.Path(p).name for p in A.state.recent_list(w.settings)])
w.fill_recent(); print("  recent menu:", [a.text() for a in w.recent_menu.actions() if a.text()][:3])
w.grab().save("/tmp/shots/state_title.png")
w.close()
