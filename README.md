# RMC Workflow — desktop app + rmctools library

Author: Tamanna Mishra (Mosaic Group) ft. Claude 
Note: some scripts mentioned here aren't in this repository. They're referenced because they help the group understand the overall workflow.

## Install (once)

```
pip install -r requirements.txt
```
(Python 3.10 or newer; on Windows use the same `python` you used for run_local_tests.py.)

## Start the app

Double-click `run_gui.bat` (Windows), `run_gui.command` (macOS) or `run_gui.sh` (Linux),
or from this folder: `python -m rmcgui`.

[ currently only works for FCC structures ]

### Your settings are remembered

* Every field on every page (files, numbers, ticked filters, the sweep table, HPC settings)
  is saved automatically every 20 s and when you close, and is back next time you open the app.
  Browse dialogs open in the last folder you used.
* **File → Save project** writes a `.rmcproj` file (plain text) in your working folder. Paths
  inside that folder are stored relative to it, so you can move the folder, copy it to another
  computer, or give it to a colleague and open it there with **File → Open project**.
  Files that can't be found are listed when the project opens.
* **File → Open recent** lists your last 8 projects. The title bar shows `*` when there are
  unsaved changes, and you're asked before anything is lost.
* **File → New project** clears the file choices but keeps numbers and HPC settings.
* You can also open a project directly: `python -m rmcgui my_study.rmcproj`.

### Working copies — your originals are never touched

In step 1, give a short **study label** (e.g. `qdamp study`) and press **Make working copy and
switch to it**. The app copies the .dat, .rmc6f and .dr into a new folder next to the originals'
folder, named

    <System>_<label>_<YYYYMMDD>_<NN>      e.g.  Ni66Cr33_qdamp-study_20261203_01

(System from the box composition; NN counts up if you make several the same day). File names
inside are kept, so RMCProfile still pairs `X.dat` with `X.rmc6f`. The folder also gets
`working_copy.json` (where each file came from, with checksums) and its own `.rmcproj`.
From then on every fix and every new file (MC boxes, gaussdist output, targets, Clapp, WC) goes
into that folder. If you try to fix files that still look like originals, the app asks first.

### .dr point-count check

Step 2 counts the data rows in the .dr and compares them with line 1 (the declared count) and
with the START_POINT/END_POINT range in the .dat. It reports text or blank lines by line number,
uneven r spacing, and END_POINT past the data or past half the box. The common ones have a
**Fix** button: rewrite line 1 with the real count, or set END_POINT to the half-box point.

Steps, in order (each page explains itself at the top):

1. Project & programs — pick the .dat (fills in .rmc6f and .dr), make a working copy, and RMCProfile_setup.bat
2. Check run files — errors / warnings / notes with Fix buttons (incl. .dr row count); edit .dat values
3. Short-range order — measure Warren–Cowley α, edit a target, Monte Carlo to reach it, Clapp
4. Thermal displacement — gaussdist with correlated motion, run for you
5. Synthetic target — RMCProfile forward calculation (dummy data), degradation filters, save .dr
6. Build HPC sweep — parameter table → checked runs + Slurm script in one zip
7. Analyse results — heatmaps, trends, convergence, D(r), outlier flags

---

# rmctools — the library under the app

Plain-Python functions behind the planned desktop GUI. No `input()` prompts;
everything can also be run from a script or notebook. Needs Python ≥ 3.10,
numpy, pandas, matplotlib. Works on Windows, macOS and Linux.

| Module | Replaces / does |
|---|---|
| `rmc6f` | one `.rmc6f` reader/writer (was copied in 4 scripts); keeps dots in file names |
| `lattice` | FCC/BCC neighbour shells and max shell for any supercell (no `Warren_Cowley_positions.txt`) |
| `wc` | `WC_calc.py` + `WCP_input_formater.py` + `WC_MC_v1.py`, plus a working WC plot |
| `clapp` | `Clapp_v3_gam_p3.py` (a missing neighbour no longer crashes it) |
| `filters` | degradation: Gaussian displacement (gaussdist-like), resolution damping, Q-broadening, termination, Lorch, offset, scale, noise |
| `datfile` | read/edit `.dat` safely; every edit is read back and verified |
| `checker` | pre-flight checks of `.dat` values and `.dat`/`.rmc6f`/`.dr` consistency |
| `sweep` | parameter table → checked per-task files + Slurm array script + zip |
| `results` | read `.chi2`, PDF csv, screen log; gather a sweep via its manifest; flag outlier runs |

## Quick examples

```python
from rmctools.rmc6f import read_rmc6f
from rmctools import wc, clapp, checker, sweep

cfg = read_rmc6f("Ni66Cr33_Random2.rmc6f")

res = wc.calculate(cfg, n_shells=5)            # structure auto-detected
wc.write_wc_dat(res, cfg)                       # Ni66Cr33_Random2_WC.dat (old format)
wc.write_fit("target_fit.txt", cfg.labels, res.alpha)
wc.plot_wc(res).savefig("wc.png")

mc = wc.monte_carlo(cfg, "target_fit.txt", n_moves=200_000, seed=1)
wc.save_mc(mc, cfg, suffix="run1")             # _postMC_run1.rmc6f + _count_run1.txt

cl = clapp.calculate(cfg); clapp.save(cl, cfg)

print(checker.format_report(checker.check_run("Ni66Cr33_Random2.dat", wall_time_min=2880)))

table = sweep.grid({"SWAP_PROBABILITY": [0.05, 0.1],
                    "NEUTRON_REAL_SPACE_DATA/RESOLUTION_CORRECTION": [0, 0.02],
                    "filter:resolution": [0, 0.03]})        # degrade the target too
sweep.build_bundle("Ni66Cr33_Random2.dat", table, "my_sweep",
                   sweep.HPCSettings(remote_dir="/mnt/parscratch/users/<you>/my_sweep",
                                     rmc_exe_dir="/path/to/RMCProfile_package/exe"))
```

`tests/compare_orig.py` checks WC and Clapp results against the original scripts.
