import os, sys, time, shutil, hashlib, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QMessageBox
app = QApplication(sys.argv)
from rmcgui import app as A
from rmcgui.common import ORG, APP, STYLE
QSettings(ORG, APP).clear()
answers = []
QMessageBox.question = staticmethod(lambda *a, **k: answers.pop(0))
app.setStyle("Fusion"); app.setStyleSheet(STYLE)

orig = pathlib.Path("/tmp/originals/s3-varying qdamp"); shutil.rmtree(orig.parent, ignore_errors=True); orig.mkdir(parents=True)
for f in ["Ni66Cr33_Random2.rmc6f", "Ni66Cr33_Random2.dr"]: shutil.copy(f"/tmp/run/{f}", orig / f)
shutil.copy("/mnt/user-data/uploads/0dd6f4a2-Ni66Cr33_Random2.dat", orig / "Ni66Cr33_Random2.dat")
L = (orig / "Ni66Cr33_Random2.dr").read_text().splitlines(); L[0] = "        3999"; (orig / "Ni66Cr33_Random2.dr").write_text("\n".join(L) + "\n")
sha = lambda d: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}
before = sha(orig)

def wait(btn):
    app.processEvents()
    while not btn.isEnabled(): app.processEvents(); time.sleep(0.03)
    for _ in range(15): app.processEvents(); time.sleep(0.02)

w = A.MainWindow(); w.resize(1280, 760); w.show()
S, C = w.pages[0], w.pages[1]
S.dat.setText(orig / "Ni66Cr33_Random2.dat"); S.dat_chosen(str(orig / "Ni66Cr33_Random2.dat"))
S.wc_label.setText("qdamp study"); app.processEvents()
print("banner (originals):", S.wc_state.text()[:70].replace("<span style='color:#b35900;font-weight:600'>", ""))
print("preview:", S.wc_preview.text(), "| parent:", S.wc_parent.text())
w.steps.setCurrentRow(0); app.processEvents(); w.grab().save("/tmp/shots/wc_step1_original.png")

w.steps.setCurrentRow(1); C.run_checks(); wait(C.run_btn)
fixes = [i for i in C._issues if i.fix]; print("fixable issues:", [i.message[:60] for i in fixes])
answers.append(QMessageBox.Cancel); C.fix(fixes[0].fix)
print("after refusing on originals, unchanged:", sha(orig) == before, "|", C.logbox.toPlainText().splitlines()[-1])
w.grab().save("/tmp/shots/wc_step2_original.png")

w.steps.setCurrentRow(0); S.make_copy(); app.processEvents()
copy = pathlib.Path(w.project.dat).parent
print("switched to:", copy.name, "| files:", sorted(p.name for p in copy.iterdir()))
print("banner (copy):", "Working copy" in S.wc_state.text(), "| project file:", w.project_file.split("/")[-1], "| title:", w.windowTitle())
w.grab().save("/tmp/shots/wc_step1_copy.png")

w.steps.setCurrentRow(1); C.run_checks(); wait(C.run_btn)
for i in [i for i in C._issues if i.fix]:
    C.fix(i.fix); wait(C.run_btn)
print("after fixing in copy:", [i.message[:70] for i in C._issues if i.level != "info"] or "no errors/warnings")
print("row-count line:", [i.message for i in C._issues if "data rows" in i.message][0][:150])
w.grab().save("/tmp/shots/wc_step2_copy.png")
print("originals still byte-identical:", sha(orig) == before)
S.make_copy(); print("second copy:", pathlib.Path(w.project.dat).parent.name)
