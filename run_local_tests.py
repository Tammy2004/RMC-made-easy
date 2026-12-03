#!/usr/bin/env python3
"""Two quick tests to run on your own computer (Windows, macOS or Linux).

  1. gaussdist through the app's wrapper (correlated motion), with sensible inputs.
  2. NEUTRON_REAL_SPACE_DUMMY_DATA: which files it writes and in what format.

Usage (from the folder that holds Ni66Cr33_Random2.dat/.rmc6f/.dr):
    python run_local_tests.py --stem Ni66Cr33_Random2

Options: --setup path/to/RMCProfile_setup.bat   (finds rmcprofile and gaussdist)
         or --rmcprofile PATH and --gaussdist PATH to the programs themselves.
Everything happens in a new folder 'local_tests'; your files are not changed.
At the end it makes local_tests_results.zip: send that back.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from rmctools import gaussdist, wc                     # noqa: E402
from rmctools.env import explain_exit, find_program, setup_env        # noqa: E402
from rmctools.datfile import DatFile                    # noqa: E402
from rmctools.rmc6f import read_rmc6f                   # noqa: E402

DUMMY_BLOCK = """NEUTRON_REAL_SPACE_DUMMY_DATA ::
> DATA_TYPE :: D(r)
> RMIN :: 0.01
> RMAX :: {rmax}
> RESOLUTION_CORRECTION :: 0.03
"""


def short_run(d: DatFile):
    d.set("ITERATION_LIMIT", 10)
    d.set("TIME_LIMIT", 2)
    d.set("PRINT_PERIOD", 5)


def strip_block(lines: list[str], keyword: str) -> list[str]:
    out, skipping = [], False
    for ln in lines:
        s = ln.strip()
        if s.upper().startswith(keyword):
            skipping = True
            continue
        if skipping and (s.startswith(">") or not s):
            continue
        skipping = False
        out.append(ln)
    return out


def add_before_flags(lines: list[str], block: str) -> list[str]:
    i = next((k for k, ln in enumerate(lines) if ln.strip().upper().startswith("FLAGS")), len(lines))
    return lines[:i] + block.rstrip("\n").split("\n") + [""] + lines[i:]


def run_rmc(folder: pathlib.Path, stem: str, exe: str, log: list[str], env=None):
    before = {p.name: p.stat().st_mtime for p in folder.iterdir()}
    t = time.time()
    try:
        p = subprocess.run([find_program(exe, env), stem], cwd=folder, text=True,
                           capture_output=True, timeout=1800, env=env,
                           stdin=subprocess.DEVNULL)
        (folder / "screen_output.txt").write_text(p.stdout + p.stderr)
        log.append(f"  exit code {p.returncode} {explain_exit(p.returncode)}, {time.time() - t:.0f} s")
    except Exception as exc:
        log.append(f"  could not run RMCProfile: {exc}")
        return
    new = sorted(n.name for n in folder.iterdir()
                 if n.name not in before or n.stat().st_mtime > before[n.name] + 0.5)
    log.append("  new/changed files: " + ", ".join(new))
    for n in new:
        if "dummy" in n.lower():
            head = (folder / n).read_text(errors="replace").splitlines()[:6]
            log.append(f"  first lines of {n}:\n    " + "\n    ".join(head))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="Ni66Cr33_Random2")
    ap.add_argument("--setup", default=None, help="RMCProfile_setup.bat (or .sh)")
    ap.add_argument("--rmcprofile", default="rmcprofile")
    ap.add_argument("--gaussdist", default="gaussdist")
    ap.add_argument("--u", type=float, default=0.006, help="variance U in Å² (Ni ~0.005 at room T)")
    a = ap.parse_args()

    env = setup_env(a.setup)
    pth = env.get("PATH") or env.get("Path", "")
    print("PATH entries added for RMCProfile:",
          [x for x in pth.split(os.pathsep) if "RMC" in x.upper()][:6])
    for prog in (a.gaussdist, a.rmcprofile):
        try:
            print(f"using {find_program(prog, env)}")
        except FileNotFoundError as exc:
            sys.exit(str(exc))
    src = pathlib.Path.cwd()
    out = src / "local_tests"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    class Log(list):
        def append(self, x):
            print(x, flush=True)
            super().append(x)
    log: list[str] = Log()
    dat = src / f"{a.stem}.dat"
    cfgp = src / f"{a.stem}.rmc6f"
    cfg = read_rmc6f(cfgp)
    data_name = DatFile.read(dat).data_blocks()[0]["keys"]["FILENAME"]

    # ---------------- 1. gaussdist
    log.append("== 1. gaussdist (correlated)")
    cut = gaussdist.suggest_cutoff(cfg)
    log.append(f"  U = {a.u} Å², bonding cutoff {cut} Å for every pair, narrowing 0.45")
    log.append(f"  started {time.strftime('%H:%M:%S')} (gaussdist builds a neighbour list for {cfg.n_atoms} atoms; can take minutes)")
    try:
        r = gaussdist.run(cfgp, out / "gaussdist" / f"{a.stem}_U{a.u}.rmc6f", a.u,
                          correlated=True, cutoffs=cut, exe=a.gaussdist, env=env)
        (out / "gaussdist" / "gaussdist_screen.txt").write_text(r.log)
        log.append(f"  OK. seeds {r.seeds}; furthest atom from its site: "
                   f"{r.max_offset_halfcells:.2f} half-cells (must stay < 0.5)")
        moved = read_rmc6f(r.output)
        same = abs(wc.calculate(moved, 3, "fcc").alpha - wc.calculate(cfg, 3, "fcc").alpha).max()
        log.append(f"  WC after displacement differs by {same:.2e} (should be 0: types unchanged)")
    except Exception as exc:
        log.append(f"  FAILED: {exc}")
        made = out / "gaussdist" / f"{a.stem}_U{a.u}.rmc6f"
        if made.exists():   # keep the head of gaussdist's file so its format can be checked
            head = made.read_text(errors="replace").splitlines()[:30]
            (out / "gaussdist" / "output_head.txt").write_text("\n".join(head) + "\n")
            log.append("  first lines of gaussdist's output saved to gaussdist/output_head.txt")

    # ---------------- 2. dummy data, two variants
    rmax = cfg.half_box
    for tag, keep_real in (("A_dummy_only", False), ("B_real_plus_dummy", True)):
        log.append(f"== 2{tag[0]}. NEUTRON_REAL_SPACE_DUMMY_DATA: {tag}")
        f = out / tag
        f.mkdir()
        shutil.copy(cfgp, f / cfgp.name)
        shutil.copy(src / data_name, f / data_name)
        d = DatFile.read(dat)
        short_run(d)
        if keep_real:
            d.set("END_POINT", int(round(rmax / 0.01)))
        lines = d.lines if keep_real else strip_block(d.lines, "NEUTRON_REAL_SPACE_DATA")
        d.lines = add_before_flags(lines, DUMMY_BLOCK.format(rmax=rmax))
        d.write(f / dat.name)
        log.append(f"  started {time.strftime('%H:%M:%S')}")
        run_rmc(f, a.stem, a.rmcprofile, log, env)

    report = "\n".join(log)
    (out / "report.txt").write_text(report + "\n")
    z = src / "local_tests_results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in out.rglob("*"):
            if p.is_file() and p.suffix not in (".rmc6f", ".his6f"):   # skip big configs
                zf.write(p, p.relative_to(src))
    print(f"\nSend back: {z}")


if __name__ == "__main__":
    main()
